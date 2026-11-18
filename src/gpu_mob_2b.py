"""GPU-accelerated mobility operator for sphere suspensions.

This module implements a pared-down variant of the CPU-oriented
`NNMob` class from `mob_op_2b_combined.py`.  Leveraging sphere-only
assumptions lets us replace quaternion-based rotations with closed-form
expressions and the analytic self-mobility of a unit-radius sphere.
The focus is squarely on fast batched velocity evaluation on the GPU,
so diagnostics (SPD checks, matrix assembly, etc.) are omitted.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional, Union
import numpy as np
import pandas as pd
import torch
import torch.profiler as profiler
from benchmarks.bench_rpy import _two_body_mu_batch, two_body_rpy_batch
from src.model_archs import TwoBodyCombined, TwoBodyMLP, load_two_body_state
from src.hashgrid_neighbors import HashGridNeighborSearch, MAX_EDGES_PER_LAUNCH



import warp as wp

TensorLike = Union[torch.Tensor, float]


@wp.func
def _skew2b(u: wp.vec3) -> wp.mat33:
    """model_archs.L3: E(u)_ab = eps_abc u_c."""
    return wp.mat33(0.0, u[2], -u[1],
                    -u[2], 0.0, u[0],
                    u[1], -u[0], 0.0)


@wp.kernel
def two_body_pair_kernel(
    positions: wp.array(dtype=wp.vec3),
    t_idx: wp.array(dtype=wp.int32),
    s_idx: wp.array(dtype=wp.int32),
    coef: wp.array2d(dtype=wp.float32),   # (P, 10): FtModel(5) | FsModel(5)
    force: wp.array2d(dtype=wp.float32),  # (N, 6)
    inv_mu: float,
    vel: wp.array2d(dtype=wp.float32),    # (N, 6), accumulated atomically
):
    """TwoBodyCombined.predict_velocity in registers: per ordered pair (t, s),
    v_t += (K_s F_t + K_t F_s) / mu with K_* assembled from the 5 + 5 predicted
    scalars on the L1/L2/L3 bases of d = (x_t - x_s)/r. K_s is symmetric (its
    TR block is RT^T), K_t is not (TR = RT) -- exactly make_mobility(is_Ms).
    Replaces the torch path's two (P, 6, 6) materializations + bmms."""
    tid = wp.tid()
    t = t_idx[tid]
    s = s_idx[tid]
    rel = positions[s] - positions[t]
    r = wp.max(wp.length(rel), 1.0e-8)
    d = -rel / r
    I3 = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    dd = wp.outer(d, d)
    pp = I3 - dd
    E = _skew2b(d)

    TT_t = coef[tid, 0] * dd + coef[tid, 1] * pp
    RT_t = coef[tid, 2] * E
    RR_t = coef[tid, 3] * dd + coef[tid, 4] * pp
    TT_s = coef[tid, 5] * dd + coef[tid, 6] * pp
    RT_s = coef[tid, 7] * E
    RR_s = coef[tid, 8] * dd + coef[tid, 9] * pp

    Ft_f = wp.vec3(force[t, 0], force[t, 1], force[t, 2])
    Ft_t = wp.vec3(force[t, 3], force[t, 4], force[t, 5])
    Fs_f = wp.vec3(force[s, 0], force[s, 1], force[s, 2])
    Fs_t = wp.vec3(force[s, 3], force[s, 4], force[s, 5])

    # K_s @ F_t: rows [TT_s, RT_s^T; RT_s, RR_s]; K_t @ F_s: [TT_t, RT_t; RT_t, RR_t]
    u = TT_s * Ft_f + wp.transpose(RT_s) * Ft_t + TT_t * Fs_f + RT_t * Fs_t
    w = RT_s * Ft_f + RR_s * Ft_t + RT_t * Fs_f + RR_t * Fs_t
    for j in range(3):
        wp.atomic_add(vel, t, j, u[j] * inv_mu)
        wp.atomic_add(vel, t, 3 + j, w[j] * inv_mu)

# Pairs per chunk in the two-body NN path. The whole edge list at once is what set
# peak VRAM at N=1M (10.34 GiB of a 15.4 GiB total); chunking here is what makes
# the n-body pair_chunk_size matter at all, since below ~10 GiB it was never the
# binding term.
#
# Swept at N=1.05M / 21.2M pairs with pair_chunk_size fixed at 2M. Overhead is
# ~0.17 ms per chunk, and peak allocation saturates at the n-body chunk's floor:
#
#   tb chunk | chunks | self+2b ms | peak alloc
#   off      |   1    |   27.95    | 10.34 GiB
#   8M       |   3    |   28.25    |  4.26 GiB
#   4M       |   6    |   29.16    |  2.51 GiB   <- knee
#   2M       |  11    |   29.65    |  2.51 GiB
#   1M       |  22    |   31.62    |  2.51 GiB
#   500k     |  43    |   35.04    |  2.51 GiB
#
# 4M sits exactly at the knee: everything below it pays per-chunk overhead for
# memory the n-body chunk is already holding. Keep this at or below ~5M, or the
# two-body path becomes the binding term again (8M does).
DEFAULT_TWO_BODY_CHUNK = 4_000_000


@wp.kernel
def rpy_pair_kernel(
    positions: wp.array(dtype=wp.vec3),
    t_idx: wp.array(dtype=wp.int32),
    s_idx: wp.array(dtype=wp.int32),
    force: wp.array2d(dtype=wp.float32),
    inv_mu: float,
    vel: wp.array2d(dtype=wp.float32),
):
    """Analytic RPY pair pass in registers (unit spheres, d >= 2): the same launch shape as the learned pair
    kernels (gather two positions and the source wrench, six atomic adds per ordered pair), so RPY and the
    learned two-body operator are compared as equally fused kernels. Matches two_body_rpy_batch (pinned at init)."""
    tid = wp.tid()
    t = t_idx[tid]
    s = s_idx[tid]
    rel = positions[t] - positions[s]
    r = wp.max(wp.length(rel), 1.0e-8)
    ir = 1.0 / r
    ir2 = ir * ir
    rh = rel * ir
    F = wp.vec3(force[s, 0], force[s, 1], force[s, 2])
    T = wp.vec3(force[s, 3], force[s, 4], force[s, 5])
    aa = 0.03978873577297384 * ir                 # 1 / (8 pi r)
    tt_i = aa * (1.0 + 0.6666666666666666 * ir2)
    tt_r = aa * (1.0 - 2.0 * ir2)
    rr = 0.019894367886486918 * ir * ir2          # 1 / (16 pi r^3)
    rt = 0.03978873577297384 * ir2                # 1 / (8 pi r^2)
    u = tt_i * F + tt_r * wp.dot(rh, F) * rh + rt * wp.cross(T, rh)
    w = rt * wp.cross(F, rh) + rr * (3.0 * wp.dot(rh, T) * rh - T)
    for j in range(3):
        wp.atomic_add(vel, t, j, u[j] * inv_mu)
        wp.atomic_add(vel, t, 3 + j, w[j] * inv_mu)


def _ensure_device(device: Union[str, torch.device, None]) -> torch.device:
    return torch.device("cuda:0")


def _as_float_tensor(data, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(data, dtype=torch.float32, device=device)


@wp.kernel
def two_body_pair_lut_kernel(
    positions: wp.array(dtype=wp.vec3),
    t_idx: wp.array(dtype=wp.int32),
    s_idx: wp.array(dtype=wp.int32),
    lut: wp.array2d(dtype=wp.float32),    # (n+1, 10) coefficients over distance
    lut_inv_dd: float,                    # n / d_max  (table spans [0, d_max])
    lut_n: int,                           # last interval index = n - 1
    force: wp.array2d(dtype=wp.float32),  # (N, 6)
    inv_mu: float,
    vel: wp.array2d(dtype=wp.float32),    # (N, 6), accumulated atomically
):
    """two_body_pair_kernel with the TwoBodyCombined heads evaluated in-kernel.

    All four head inputs are functions of the pair distance alone, so the two
    MLPs are a 1-D map d -> 10 coefficients; the ctor tabulates it densely
    (init-time self-check pins the interpolation against the exact heads) and
    this kernel linearly interpolates -- no GEMMs, no activation traffic, and
    the whole 2b pair pass becomes this single launch."""
    tid = wp.tid()
    t = t_idx[tid]
    s = s_idx[tid]
    rel = positions[s] - positions[t]
    r = wp.max(wp.length(rel), 1.0e-8)
    d = -rel / r

    tt = wp.clamp(r * lut_inv_dd, 0.0, float(lut_n))
    i0 = wp.min(int(wp.floor(tt)), lut_n - 1)
    f = tt - float(i0)
    i1 = i0 + 1

    I3 = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    dd = wp.outer(d, d)
    pp = I3 - dd
    E = _skew2b(d)

    c0 = lut[i0, 0] + f * (lut[i1, 0] - lut[i0, 0])
    c1 = lut[i0, 1] + f * (lut[i1, 1] - lut[i0, 1])
    c2 = lut[i0, 2] + f * (lut[i1, 2] - lut[i0, 2])
    c3 = lut[i0, 3] + f * (lut[i1, 3] - lut[i0, 3])
    c4 = lut[i0, 4] + f * (lut[i1, 4] - lut[i0, 4])
    c5 = lut[i0, 5] + f * (lut[i1, 5] - lut[i0, 5])
    c6 = lut[i0, 6] + f * (lut[i1, 6] - lut[i0, 6])
    c7 = lut[i0, 7] + f * (lut[i1, 7] - lut[i0, 7])
    c8 = lut[i0, 8] + f * (lut[i1, 8] - lut[i0, 8])
    c9 = lut[i0, 9] + f * (lut[i1, 9] - lut[i0, 9])

    TT_t = c0 * dd + c1 * pp
    RT_t = c2 * E
    RR_t = c3 * dd + c4 * pp
    TT_s = c5 * dd + c6 * pp
    RT_s = c7 * E
    RR_s = c8 * dd + c9 * pp

    Ft_f = wp.vec3(force[t, 0], force[t, 1], force[t, 2])
    Ft_t = wp.vec3(force[t, 3], force[t, 4], force[t, 5])
    Fs_f = wp.vec3(force[s, 0], force[s, 1], force[s, 2])
    Fs_t = wp.vec3(force[s, 3], force[s, 4], force[s, 5])

    u = TT_s * Ft_f + wp.transpose(RT_s) * Ft_t + TT_t * Fs_f + RT_t * Fs_t
    w = RT_s * Ft_f + RR_s * Ft_t + RT_t * Fs_f + RR_t * Fs_t
    for j in range(3):
        wp.atomic_add(vel, t, j, u[j] * inv_mu)
        wp.atomic_add(vel, t, 3 + j, w[j] * inv_mu)


# Two-body pair kernel with a TwoBodyMLP trunk evaluated in registers (two_body_backend "mlp"). It is
# two_body_pair_lut_kernel with the table read replaced by the trunk, whose weights are compiled in as float32
# literals: warp kernels cannot index Python constants, and reading ~1.5k weights from a device array per pair
# would add a load per multiply-add. The source is generated per weight set (keyed by its hash) and imported
# from NEMO_KERNEL_DIR (default: a per-user temp dir); warp's kernel cache keys on the same source, so a
# rebuild costs one compile per machine. 1M two-drop on an RTX 4060 Laptop: self+2b pass 48.3 vs 49.4 ms (LUT).
_MLP_KERNEL_TEMPLATE = '''# generated by src/gpu_mob_2b.py (_mlp_pair_kernel) -- do not edit
import warp as wp


@wp.func
def _skew(u: wp.vec3) -> wp.mat33:
    """_skew2b / model_archs.L3: E(u)_ab = eps_abc u_c."""
    return wp.mat33(0.0, u[2], -u[1],
                    -u[2], 0.0, u[0],
                    u[1], -u[0], 0.0)


@wp.kernel
def two_body_pair_mlp_kernel(
    positions: wp.array(dtype=wp.vec3),
    t_idx: wp.array(dtype=wp.int32),
    s_idx: wp.array(dtype=wp.int32),
    force: wp.array2d(dtype=wp.float32),
    inv_mu: float,
    vel: wp.array2d(dtype=wp.float32),
):
    tid = wp.tid()
    t = t_idx[tid]
    s = s_idx[tid]
    rel = positions[s] - positions[t]
    r = wp.max(wp.length(rel), 1.0e-8)
    d = -rel / r
{trunk}

    I3 = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    dd = wp.outer(d, d)
    pp = I3 - dd
    E = _skew(d)
    TT_t = c0 * dd + c1 * pp
    RT_t = c2 * E
    RR_t = c3 * dd + c4 * pp
    TT_s = c5 * dd + c6 * pp
    RT_s = c7 * E
    RR_s = c8 * dd + c9 * pp
    Ft_f = wp.vec3(force[t, 0], force[t, 1], force[t, 2])
    Ft_t = wp.vec3(force[t, 3], force[t, 4], force[t, 5])
    Fs_f = wp.vec3(force[s, 0], force[s, 1], force[s, 2])
    Fs_t = wp.vec3(force[s, 3], force[s, 4], force[s, 5])
    u = TT_s * Ft_f + wp.transpose(RT_s) * Ft_t + TT_t * Fs_f + RT_t * Fs_t
    w = RT_s * Ft_f + RR_s * Ft_t + RT_t * Fs_f + RR_t * Fs_t
    for j in range(3):
        wp.atomic_add(vel, t, j, u[j] * inv_mu)
        wp.atomic_add(vel, t, 3 + j, w[j] * inv_mu)
'''


def _mlp_pair_kernel(model: TwoBodyMLP, median: float, contact: float):
    """Generate, write and import the "mlp" pair kernel for this trunk's weights; returns the warp kernel."""
    lin = [m for m in model.trunk if isinstance(m, torch.nn.Linear)]
    assert len(lin) == 3 and lin[0].in_features == 4 and lin[2].out_features == 10, model.trunk
    (W1, b1), (W2, b2), (W3, b3) = [(m.weight.detach().float().cpu().numpy(), m.bias.detach().float().cpu().numpy())
                                    for m in lin]

    def lit(x):
        return f"wp.float32({float(x)!r})"

    H = W1.shape[0]
    body = [f"    rs = r - {lit(median)}", "    x0 = r", "    x1 = rs * rs", "    x2 = x1 * x1",
            f"    x3 = r - {lit(contact)}"]
    for j in range(H):
        body.append(f"    h{j} = wp.tanh(" + " + ".join([lit(b1[j])] + [f"{lit(W1[j, i])} * x{i}" for i in range(4)]) + ")")
    for k in range(H):
        body.append(f"    g{k} = wp.tanh(" + " + ".join([lit(b2[k])] + [f"{lit(W2[k, j])} * h{j}" for j in range(H)]) + ")")
    for o in range(10):
        body.append(f"    c{o} = " + " + ".join([lit(b3[o])] + [f"{lit(W3[o, k])} * g{k}" for k in range(H)]))
    src = _MLP_KERNEL_TEMPLATE.replace("{trunk}", "\n".join(body))
    key = hashlib.sha1(src.encode()).hexdigest()[:16]
    gen_dir = Path(os.environ.get("NEMO_KERNEL_DIR") or Path(tempfile.gettempdir()) / f"nemo_kernels_{os.getuid()}")
    gen_dir.mkdir(parents=True, exist_ok=True)
    path = gen_dir / f"two_body_mlp_{key}.py"
    if not path.exists() or path.read_text() != src:
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp.write_text(src)
        os.replace(tmp, path)   # atomic: concurrent processes never import a half-written file
    name = f"nemo_two_body_mlp_{key}"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name].two_body_pair_mlp_kernel


class TwoBodyCoeffKernel(torch.nn.Module):
    """Pair features + both TwoBodyCombined heads -> (P, 10) coefficients.
    The geometry-to-velocity part runs in two_body_pair_kernel (warp)."""

    def __init__(self, model: torch.nn.Module, median: torch.Tensor,
                 contact_distance: torch.Tensor) -> None:
        super().__init__()
        self.model = model
        self.register_buffer("median", median.detach().clone())
        self.register_buffer("contact_distance", contact_distance.detach().clone())

    def forward(self, positions, t_c, s_c):
        rel = positions[s_c] - positions[t_c]
        dist = torch.linalg.norm(rel, dim=-1, keepdim=True).clamp_min(1e-8)
        r_shift = dist - self.median
        r_sq = r_shift * r_shift
        X4 = torch.cat([dist, r_sq, r_sq * r_sq, dist - self.contact_distance], -1)
        return self.model.coefficients(X4)


class PairVelKernel(torch.nn.Module):
    """Fused pairwise NN contribution with feature construction.

    This wraps the previous _two_body_velocity body so it can be compiled
    as a single graph and called from the main apply() path.
    """

    def __init__(self, model: torch.nn.Module, median: torch.Tensor, contact_distance: torch.Tensor):
        super().__init__()
        self.model = model
        # register buffers so device/dtype moves are handled automatically
        self.register_buffer("median", median.detach().clone())
        self.register_buffer("contact_distance", contact_distance.detach().clone())

    def forward(
        self,
        rel_selected: torch.Tensor,
        target_indices: torch.Tensor,
        source_indices: torch.Tensor,
        force: torch.Tensor,
        viscosity: TensorLike,
    ) -> torch.Tensor:
        if target_indices.numel() == 0:
            return torch.zeros_like(force)
        dist = torch.linalg.norm(rel_selected, dim=-1, keepdim=True).clamp_min(1e-8)

        r_shift = dist - self.median
        r_sq = r_shift * r_shift
        r_quad = r_sq * r_sq
        min_dist = dist - self.contact_distance
        features = torch.cat([rel_selected, dist, r_sq, r_quad, min_dist], dim=-1)

        force_target = force[target_indices]
        force_source = force[source_indices]

        mu_tensor = torch.as_tensor(
            viscosity, dtype=force.dtype, device=force.device
        )
        # Collapse per-particle viscosity to scalar for pair-level computation.
        if mu_tensor.ndim >= 1 and mu_tensor.numel() > 1:
            mu_tensor = mu_tensor[0]

        with torch.no_grad():
            vel = self.model.predict_velocity(features, force_target, force_source, mu_tensor)

        contribution = torch.zeros_like(force)
        contribution.index_add_(0, target_indices, vel)
        return contribution


class NNMobTorch:
    """GPU-ready mobility operator using TorchScript surrogates."""

    def __init__(
        self,
        shape: str,
        self_nn_path: str,
        two_nn_path: str,
        near_field: str,
        far_field: str,
        switch_dist: float = 6.0,
        device: Union[str, torch.device, None] = None,
        two_body_chunk_size: int = DEFAULT_TWO_BODY_CHUNK,
        two_body_backend: Optional[str] = None,
        rpy_backend: Optional[str] = None,
    ) -> None:
        if near_field not in ["nn", "rpy"]:
            raise ValueError(f"Invalid near_field: {near_field}")
        if far_field not in ["rpy", None]:
             raise ValueError(f"Invalid far_field: {far_field}")

        if shape != "sphere":
            raise ValueError("gpu_mob_2b.NNMob currently supports spheres only")

        self.shape = shape
        self.near_field = near_field
        self.far_field = far_field
        self.switch_dist = switch_dist
        self.two_body_chunk_size = two_body_chunk_size
        self.device = _ensure_device(device)

        self._neighbor_search = HashGridNeighborSearch(device=self.device)

        self.contact_distance = torch.tensor(2.0, dtype=torch.float32, device=self.device)
        self.median = torch.tensor(5.01, dtype=torch.float32, device=self.device)

        assert two_nn_path.endswith(".wt"), "Expected .wt weights for two_nn_path; TorchScript .pt is not supported here"
        state_dict = torch.load(two_nn_path, weights_only=True)
        model = load_two_body_state(state_dict)   # TwoBodyMLP (current stack) or TwoBodyCombined
        model.eval()
        is_mlp = isinstance(model, TwoBodyMLP)
        model = model.to(self.device)
        # Keep base model compiled for its internal ops
        model = torch.compile(model, mode="max-autotune", backend="inductor", dynamic=True)


        # model = torch.jit.load(two_nn_path, map_location=self.device).eval()
        
        self.two_nn = model
        # Build a fused, compiled kernel for pairwise NN velocity contribution
        self._pair_kernel = PairVelKernel(self.two_nn, self.median, self.contact_distance).to(self.device)
        self._pair_kernel_compiled = torch.compile(
            self._pair_kernel, mode="max-autotune", backend="inductor", dynamic=True
        )
        # "mlp" (default for a TwoBodyMLP, the current stack's net): the trunk is
        # evaluated in registers inside the warp pair kernel, weights compiled in;
        # "lut" (default for TwoBodyCombined): the heads collapse to a 1-D function
        # of distance, tabulated at init and interpolated inside the warp kernel;
        # "fused": coefficients in torch, K assembly + force products in warp;
        # "torch": the original all-torch path.
        if two_body_backend is None:
            two_body_backend = "mlp" if is_mlp else "lut"
        assert two_body_backend in ("mlp", "lut", "fused", "torch"), two_body_backend
        assert is_mlp or two_body_backend != "mlp", "two_body_backend 'mlp' needs TwoBodyMLP weights"
        self.two_body_backend = two_body_backend
        # torch.compile returns a wrapper around the same module; keep the plain
        # module so the coeff kernel traces the raw heads without nesting.
        self._coeff_kernel = TwoBodyCoeffKernel(
            model._orig_mod if hasattr(model, "_orig_mod") else model,
            self.median, self.contact_distance).to(self.device)
        self._coeff_kernel_compiled = torch.compile(
            self._coeff_kernel, mode="max-autotune", backend="inductor", dynamic=True
        )
        if self.two_body_backend == "lut":
            self._build_two_body_lut()
        if self.two_body_backend == "mlp":
            self._build_two_body_mlp_kernel()
        self.self_nn_path = self_nn_path  # kept for API compatibility; not used.

        # Optionally compile the RPY velocity computation. We wrap the existing
        # method logic in a nn.Module so torch.compile can capture the graph.
        class _RPYKernelModule(torch.nn.Module):
            def __init__(self, parent: 'NNMobTorch'):
                super().__init__()
                self.parent = parent

            def forward(self, rel_vecs: torch.Tensor, src_wrench: torch.Tensor, viscosity: TensorLike) -> torch.Tensor:
                return self.parent._rpy_velocity(rel_vecs, src_wrench, viscosity)

        self._rpy_kernel = _RPYKernelModule(self).to(self.device)
        self._rpy_velocity_compiled = torch.compile(self._rpy_kernel, mode="max-autotune", backend="inductor", dynamic=True)
        # Near-field RPY pass: "warp" (default) = rpy_pair_kernel, one fused launch like the learned pair
        # kernels; "torch" = the batched 12x12-matrix path above (through 2026-11-18: 55.7 ms and 39 GB at 1M
        # on the H200, against 8.3 ms for the learned kernel -- an unfused baseline). The dense far_field="rpy"
        # mode keeps the torch path.
        if rpy_backend is None:
            rpy_backend = os.environ.get("NEMO_RPY_BACKEND", "warp")
        assert rpy_backend in ("warp", "torch"), rpy_backend
        self.rpy_backend = rpy_backend
        if near_field == "rpy" and rpy_backend == "warp":
            self._check_rpy_kernel()


    @torch.no_grad()
    def get_neighbor_pairs(self, pos):
        # 6 is the classic operating point; 8 is the moments/pc8 stack's, where the
        # 2b NN (trained to d = 8) is the base out to the far-field switch.
        assert self.switch_dist in (6.0, 8.0), self.switch_dist
        pos = pos.contiguous()
        t_idx, s_idx = self._neighbor_search.get_edge_indexes(
            pos, self.switch_dist, verbose=False
        )

        # Assert targets are nondecreasing (grouped/sorted by target):
        assert torch.all(t_idx[1:] >= t_idx[:-1]), "hashgrid edge_index[0] (targets) is not sorted"

        return t_idx, s_idx

    # ------------------------------------------------------------------
    # Self interaction (analytic for unit-radius spheres)
    # ------------------------------------------------------------------
    def _self_velocity(self, force: torch.Tensor, viscosity: TensorLike) -> torch.Tensor:
        torch.cuda.synchronize()
        start = time.perf_counter()
        mu_tensor = torch.as_tensor(viscosity, dtype=torch.float32, device=self.device)
        if mu_tensor.ndim == 0 or mu_tensor.numel() == 1:
            mu_tensor = mu_tensor.repeat(force.shape[0])
        elif mu_tensor.shape[0] != force.shape[0]:
            raise ValueError("Viscosity tensor must be scalar or batch-aligned")

        mu_tensor = mu_tensor.to(force.dtype)

        inv_6pi_mu = (1.0 / (6.0 * math.pi)) / mu_tensor
        inv_8pi_mu = (1.0 / (8.0 * math.pi)) / mu_tensor

        u = inv_6pi_mu.unsqueeze(-1) * force[:, :3]
        omega = inv_8pi_mu.unsqueeze(-1) * force[:, 3:]
        res = torch.cat([u, omega], dim=-1)
        torch.cuda.synchronize()
        end = time.perf_counter()
        #print(f"Self velocity computation time: {(end - start)*1000:.6f} ms")
        return res


    def _rpy_velocity(
        self,
        rel_vecs: torch.Tensor,
        Ft: torch.Tensor,
        viscosity: TensorLike,
    ) -> torch.Tensor:
        """Far-field Rotne-Prager-Yamakawa mobility via validated reference."""
        inv_mu = torch.as_tensor(1 / viscosity, dtype=torch.float32, device=rel_vecs.device)
        # Collapse per-particle viscosity to scalar for pair-level computation,
        # and ensure broadcastable shape (*, 1) for the final multiply.
        if inv_mu.ndim >= 1 and inv_mu.numel() > 1:
            inv_mu = inv_mu[0]

        dtype = rel_vecs.dtype
        device = rel_vecs.device
        assert Ft.device == rel_vecs.device
        assert Ft.dtype == rel_vecs.dtype
        
        batch_size = rel_vecs.shape[0]
        radii = torch.ones((batch_size, 2), dtype=dtype, device=device)

        mobility_batch = two_body_rpy_batch(rel_vecs, radii)
                
        # origin = torch.zeros((batch_size, 1, 3), dtype=dtype, device=device)
        # rel_vecs_reshaped = rel_vecs.unsqueeze(1)
        # centres = torch.cat((origin, rel_vecs_reshaped), dim=1)
        # mobility_batch = _two_body_mu_batch(centres, radii)


        target_idx = 0
        source_idx = 1
        offset_rot = 3 * 2  # 3 * n

        trans_rows = slice(3 * target_idx, 3 * (target_idx + 1))
        rot_rows = slice(offset_rot + 3 * target_idx, offset_rot + 3 * (target_idx + 1))
        force_cols = slice(3 * source_idx, 3 * (source_idx + 1))
        torque_cols = slice(offset_rot + 3 * source_idx, offset_rot + 3 * (source_idx + 1))

        tt = mobility_batch[:, trans_rows, force_cols]
        tr = mobility_batch[:, trans_rows, torque_cols]
        rt = mobility_batch[:, rot_rows, force_cols]
        rr = mobility_batch[:, rot_rows, torque_cols]

        force = Ft[:, :3].unsqueeze(-1)
        torque = Ft[:, 3:].unsqueeze(-1)

        trans_vel = torch.bmm(tt, force).squeeze(-1) + torch.bmm(tr, torque).squeeze(-1)
        rot_vel = torch.bmm(rt, force).squeeze(-1) + torch.bmm(rr, torque).squeeze(-1)

        result = torch.cat((trans_vel, rot_vel), dim=-1)

        return result * inv_mu

    # ------------------------------------------------------------------
    # Two-body NN contribution
    # ------------------------------------------------------------------
    def _two_body_velocity(
        self,
        rel_vecs: torch.Tensor,
        target_indices: torch.Tensor,
        source_indices: torch.Tensor,
        force: torch.Tensor,
        viscosity: TensorLike,
    ) -> torch.Tensor:
        if target_indices.numel() == 0:
            return torch.zeros_like(force)

        rel_selected = rel_vecs[target_indices, source_indices]
        dist = torch.linalg.norm(rel_selected, dim=-1, keepdim=True).clamp_min(1e-8)

        r_shift = dist - self.median
        r_sq = r_shift * r_shift
        r_quad = r_sq * r_sq
        min_dist = dist - self.contact_distance
        features = torch.cat([rel_selected, dist, r_sq, r_quad, min_dist], dim=-1)

        force_target = force[target_indices]
        force_source = force[source_indices]
        mu_tensor = torch.as_tensor(viscosity, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            vel = self.two_nn.predict_velocity(features, force_target, force_source, mu_tensor)

        contribution = torch.zeros_like(force)
        contribution.index_add_(0, target_indices, vel)
        return contribution

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _two_body_velocity(
        self,
        positions: torch.Tensor,
        t_idx: torch.Tensor,
        s_idx: torch.Tensor,
        force: torch.Tensor,
        viscosity: TensorLike,
    ) -> torch.Tensor:
        """Two-body NN pair contribution, in chunks of two_body_chunk_size pairs.

        Mirrors Mob_Nbody_Torch.get_nbody_velocity. Two properties are load-bearing
        and match the constraints documented there:

        The loop stays in Python, outside the compiled region. Its bound is the pair
        count, which drifts every timestep in a dynamics run; inside torch.compile
        that is a guard on the exact value, so a recompile per step until
        recompile_limit trips and dynamo falls back to eager permanently -- ~2.4x
        slower with no error raised.

        mark_dynamic on the pair dimension keeps the short trailing chunk on the same
        graph as the full ones instead of specialising a second.

        rel is built per chunk rather than once up front, so the (num_pairs, 3) gather
        and its two temporaries never exist at full size.
        """
        num_pairs = int(t_idx.shape[0])
        chunk = self.two_body_chunk_size

        if self.two_body_backend == "mlp":
            return self._two_body_velocity_mlp(
                positions, t_idx, s_idx, force, viscosity)
        if self.two_body_backend == "lut":
            return self._two_body_velocity_lut(
                positions, t_idx, s_idx, force, viscosity)
        if self.two_body_backend == "fused":
            return self._two_body_velocity_fused(
                positions, t_idx, s_idx, force, viscosity)

        if chunk <= 0 or num_pairs <= chunk:
            rel = positions[s_idx] - positions[t_idx]
            return self._pair_kernel_compiled(rel, t_idx, s_idx, force, viscosity)

        velocities = torch.zeros_like(force)
        for start in range(0, num_pairs, chunk):
            end = min(start + chunk, num_pairs)
            t_c, s_c = t_idx[start:end], s_idx[start:end]
            rel_c = positions[s_c] - positions[t_c]
            torch._dynamo.mark_dynamic(rel_c, 0)
            torch._dynamo.mark_dynamic(t_c, 0)
            torch._dynamo.mark_dynamic(s_c, 0)
            # The kernel index_add_s into its own zeros_like(force), so each chunk
            # returns a full (N,6) carrying only its own targets.
            velocities += self._pair_kernel_compiled(
                rel_c, t_c, s_c, force, viscosity)
        return velocities

    # Table resolution: 16384 intervals over [0, 8.01] (interval 4.9e-4). The
    # heads are tanh-smooth, so linear interpolation lands ~1e-7 from the exact
    # MLPs; the init self-check enforces 1e-4 (relative to each coefficient's
    # scale) at interval midpoints, the worst case for linear interpolation.
    TWO_BODY_LUT_N = 16384
    TWO_BODY_LUT_DMAX = 8.01

    @torch.no_grad()
    def _two_body_lut_coeffs(self, heads64, dist: torch.Tensor) -> torch.Tensor:
        """float64 head evaluation (P, 10) at distances (P,).

        Deliberately double precision through a copied model: the global matmul
        precision is \'high\' (TF32) in the benchmarks, which would bake ~1e-3
        of GEMM noise into both the table and its \'exact\' reference -- the
        self-check tripped on exactly that. Built this way the table is *more*
        accurate than the TF32 GEMM path it replaces."""
        d = dist.unsqueeze(1).double()
        r_shift = d - self.median.double()
        r_sq = r_shift * r_shift
        X4 = torch.cat([d, r_sq, r_sq * r_sq, d - self.contact_distance.double()], 1)
        return heads64.coefficients(X4)

    @torch.no_grad()
    def _build_two_body_lut(self) -> None:
        n, dmax = self.TWO_BODY_LUT_N, self.TWO_BODY_LUT_DMAX
        heads64 = copy.deepcopy(self._coeff_kernel.model).double()
        grid = torch.linspace(0.0, dmax, n + 1, device=self.device)
        tab64 = self._two_body_lut_coeffs(heads64, grid)
        self._two_body_lut = tab64.float().contiguous()
        self._two_body_lut_inv_dd = n / dmax
        # Self-check at interval midpoints (worst case for linear interpolation).
        mids = 0.5 * (grid[:-1] + grid[1:])
        exact = self._two_body_lut_coeffs(heads64, mids)
        interp = 0.5 * (tab64[:-1] + tab64[1:])
        scale = exact.abs().amax(0).clamp_min(1e-6)
        err = ((interp - exact).abs() / scale).amax().item()
        print(f"[NNMobTorch] 2b LUT self-check: max rel deviation {err:.3e} "
              f"({n} intervals over [0, {dmax}])")
        assert err < 1e-4, f"2b coefficient table too coarse: {err:.3e}"

    @torch.no_grad()
    def _rpy_velocity_warp(self, positions, t_idx, s_idx, force, viscosity) -> torch.Tensor:
        """Near-field RPY pair pass as one warp launch per MAX_EDGES_PER_LAUNCH segment (rpy_pair_kernel)."""
        velocities = torch.zeros_like(force)
        num_pairs = int(t_idx.shape[0])
        if num_pairs == 0:
            return velocities
        mu = torch.as_tensor(viscosity, dtype=torch.float32, device=self.device)
        if mu.ndim >= 1 and mu.numel() > 1:
            mu = mu[0]
        inv_mu = float(1.0 / mu)
        t_idx, s_idx = t_idx.contiguous(), s_idx.contiguous()
        stream = wp.stream_from_torch(torch.cuda.current_stream(self.device))
        with wp.ScopedStream(stream):
            for p0 in range(0, num_pairs, MAX_EDGES_PER_LAUNCH):
                p1 = min(p0 + MAX_EDGES_PER_LAUNCH, num_pairs)
                wp.launch(
                    rpy_pair_kernel, dim=p1 - p0,
                    inputs=(wp.from_torch(positions.contiguous(), dtype=wp.vec3),
                            wp.from_torch(t_idx[p0:p1], dtype=wp.int32),
                            wp.from_torch(s_idx[p0:p1], dtype=wp.int32),
                            wp.from_torch(force.contiguous()), inv_mu,
                            wp.from_torch(velocities)),
                    stream=stream)
        return velocities

    @torch.no_grad()
    def _check_rpy_kernel(self) -> None:
        """Pin rpy_pair_kernel against two_body_rpy_batch (the torch path): pairs at d = 2..8 in random
        directions, random wrenches."""
        P = 256
        g = torch.Generator().manual_seed(0)
        dist = torch.linspace(2.0, 8.0, P)
        u = torch.randn(P, 3, generator=g)
        u = u / u.norm(dim=1, keepdim=True)
        pos = torch.zeros(2 * P, 3)
        pos[1::2] = dist[:, None] * u
        force = torch.randn(2 * P, 6, generator=g)
        dev = self.device
        t_idx = torch.arange(0, 2 * P, 2, dtype=torch.int32, device=dev)
        s_idx = t_idx + 1
        pos, force = pos.to(dev), force.to(dev)
        vel = self._rpy_velocity_warp(pos, t_idx, s_idx, force, 1.0)[0::2]
        ref = self._rpy_velocity(pos[0::2] - pos[1::2], force[1::2], 1.0)
        err = ((vel - ref).norm() / ref.norm()).item()
        err_w = ((vel[:, 3:] - ref[:, 3:]).norm() / ref[:, 3:].norm()).item()
        print(f"[NNMobTorch] RPY pair kernel (fused warp launch) self-check: rel deviation {err:.3e} "
              f"(angular {err_w:.3e}) vs the torch path")
        assert err < 1e-5 and err_w < 1e-5, f"RPY pair kernel disagrees with two_body_rpy_batch: {err:.3e}"

    @torch.no_grad()
    def _build_two_body_mlp_kernel(self) -> None:
        """Compile the trunk into the pair kernel, then pin the kernel against the torch model: pairs at
        d = 2.02..8 in random directions with random wrenches on both spheres, target velocity from the kernel
        vs K_s F_t + K_t F_s from predict_mobility in float64."""
        model = self._coeff_kernel.model
        self._two_body_mlp_kernel = _mlp_pair_kernel(model, float(self.median), float(self.contact_distance))
        P = 256
        g = torch.Generator().manual_seed(0)
        dist = torch.linspace(2.02, 8.0, P, dtype=torch.float64)
        u = torch.randn(P, 3, generator=g, dtype=torch.float64)
        u = u / u.norm(dim=1, keepdim=True)
        pos = torch.zeros(2 * P, 3, dtype=torch.float64)   # every target at the origin (fp32 positions stay exact);
        pos[1::2] = dist[:, None] * u                      # only the listed pairs interact
        force = torch.randn(2 * P, 6, generator=g, dtype=torch.float64)
        t_idx = torch.arange(0, 2 * P, 2, dtype=torch.int32)
        s_idx = t_idx + 1
        dev = self.device
        vel = self._two_body_velocity_mlp(pos.float().to(dev), t_idx.to(dev), s_idx.to(dev),
                                          force.float().to(dev), 1.0)[0::2].double().cpu()
        m64 = copy.deepcopy(model).double().cpu()
        r_sq = (dist - float(self.median)) ** 2
        X = torch.cat([dist[:, None] * u, dist[:, None], r_sq[:, None], (r_sq * r_sq)[:, None],
                       (dist - float(self.contact_distance))[:, None]], 1)
        c = m64.coefficients(X[:, 3:]).float()   # fp64 trunk; the tensor bases (L1..L3) are fp32
        d_vec = -u.float()
        K_t = m64.make_mobility(c[:, :5], d_vec, False).double()
        K_s = m64.make_mobility(c[:, 5:], d_vec, True).double()
        ref = (K_s @ force[0::2, :, None] + K_t @ force[1::2, :, None])[..., 0]
        err = ((vel - ref).norm() / ref.norm()).item()
        print(f"[NNMobTorch] 2b MLP kernel ({model.hidden}-wide trunk in registers) self-check: "
              f"rel deviation {err:.3e} vs the torch model")
        assert err < 1e-5, f"2b MLP kernel disagrees with the model: {err:.3e}"

    @torch.no_grad()
    def _two_body_velocity_mlp(
        self,
        positions: torch.Tensor,
        t_idx: torch.Tensor,
        s_idx: torch.Tensor,
        force: torch.Tensor,
        viscosity: TensorLike,
    ) -> torch.Tensor:
        """Whole 2b pair pass as one warp launch with the TwoBodyMLP trunk in registers (as the LUT path, no torch
        work per pair); above MAX_EDGES_PER_LAUNCH pairs, one launch per segment."""
        velocities = torch.zeros_like(force)
        num_pairs = int(t_idx.shape[0])
        if num_pairs == 0:
            return velocities
        mu = torch.as_tensor(viscosity, dtype=torch.float32, device=self.device)
        if mu.ndim >= 1 and mu.numel() > 1:
            mu = mu[0]
        inv_mu = float(1.0 / mu)
        t_idx, s_idx = t_idx.contiguous(), s_idx.contiguous()
        stream = wp.stream_from_torch(torch.cuda.current_stream(self.device))
        with wp.ScopedStream(stream):
            for p0 in range(0, num_pairs, MAX_EDGES_PER_LAUNCH):
                p1 = min(p0 + MAX_EDGES_PER_LAUNCH, num_pairs)
                wp.launch(
                    self._two_body_mlp_kernel, dim=p1 - p0,
                    inputs=(wp.from_torch(positions.contiguous(), dtype=wp.vec3),
                            wp.from_torch(t_idx[p0:p1], dtype=wp.int32),
                            wp.from_torch(s_idx[p0:p1], dtype=wp.int32),
                            wp.from_torch(force.contiguous()), inv_mu,
                            wp.from_torch(velocities)),
                    stream=stream)
        return velocities

    @torch.no_grad()
    def _two_body_velocity_lut(
        self,
        positions: torch.Tensor,
        t_idx: torch.Tensor,
        s_idx: torch.Tensor,
        force: torch.Tensor,
        viscosity: TensorLike,
    ) -> torch.Tensor:
        """Whole 2b pair pass as one warp launch (no torch work per pair); above
        MAX_EDGES_PER_LAUNCH pairs (int32 warp launch grid), one per segment."""
        velocities = torch.zeros_like(force)
        num_pairs = int(t_idx.shape[0])
        if num_pairs == 0:
            return velocities
        mu = torch.as_tensor(viscosity, dtype=torch.float32, device=self.device)
        if mu.ndim >= 1 and mu.numel() > 1:
            mu = mu[0]
        inv_mu = float(1.0 / mu)
        t_idx, s_idx = t_idx.contiguous(), s_idx.contiguous()
        stream = wp.stream_from_torch(torch.cuda.current_stream(self.device))
        with wp.ScopedStream(stream):
            for p0 in range(0, num_pairs, MAX_EDGES_PER_LAUNCH):
                p1 = min(p0 + MAX_EDGES_PER_LAUNCH, num_pairs)
                wp.launch(
                    two_body_pair_lut_kernel, dim=p1 - p0,
                    inputs=(wp.from_torch(positions.contiguous(), dtype=wp.vec3),
                            wp.from_torch(t_idx[p0:p1], dtype=wp.int32),
                            wp.from_torch(s_idx[p0:p1], dtype=wp.int32),
                            wp.from_torch(self._two_body_lut),
                            float(self._two_body_lut_inv_dd),
                            int(self.TWO_BODY_LUT_N),
                            wp.from_torch(force.contiguous()), inv_mu,
                            wp.from_torch(velocities)),
                    stream=stream)
        return velocities

    @torch.no_grad()
    def _two_body_velocity_fused(
        self,
        positions: torch.Tensor,
        t_idx: torch.Tensor,
        s_idx: torch.Tensor,
        force: torch.Tensor,
        viscosity: TensorLike,
    ) -> torch.Tensor:
        """Fused two-body path: chunked compiled MLP -> warp assembly kernel
        accumulating atomically into the returned (N, 6) buffer."""
        velocities = torch.zeros_like(force)
        num_pairs = int(t_idx.shape[0])
        if num_pairs == 0:
            return velocities
        mu = torch.as_tensor(viscosity, dtype=torch.float32, device=self.device)
        if mu.ndim >= 1 and mu.numel() > 1:
            mu = mu[0]
        inv_mu = float(1.0 / mu)
        force_c = force.contiguous()
        pos_c = positions.contiguous()
        chunk = self.two_body_chunk_size if self.two_body_chunk_size > 0 else num_pairs
        stream = wp.stream_from_torch(torch.cuda.current_stream(self.device))
        with wp.ScopedStream(stream):
            p_w = wp.from_torch(pos_c, dtype=wp.vec3)
            f_w = wp.from_torch(force_c)
            v_w = wp.from_torch(velocities)
            for start in range(0, num_pairs, chunk):
                end = min(start + chunk, num_pairs)
                t_c, s_c = t_idx[start:end], s_idx[start:end]
                torch._dynamo.mark_dynamic(t_c, 0)
                torch._dynamo.mark_dynamic(s_c, 0)
                coef = self._coeff_kernel_compiled(pos_c, t_c, s_c).contiguous()
                wp.launch(
                    two_body_pair_kernel, dim=end - start,
                    inputs=(p_w,
                            wp.from_torch(t_c.contiguous(), dtype=wp.int32),
                            wp.from_torch(s_c.contiguous(), dtype=wp.int32),
                            wp.from_torch(coef), f_w, inv_mu, v_w),
                    stream=stream)
        return velocities

    @torch.no_grad()
    def apply(self, positions: torch.Tensor,
           orientations: torch.Tensor,
           force: torch.Tensor, viscosity: TensorLike,
           t_idx = None, s_idx = None) -> torch.Tensor:
        """Return particle velocities for the supplied configuration.

        Parameters
        ----------
        positions : torch.Tensor, shape (N, 3)
            Particle positions (x, y, z).
        orientations : torch.Tensor, shape (N, 4)
            Particle quaternions (qx, qy, qz, qw). Ignored for spheres.
        force : array-like, shape (N, 6)
            Force and torque vectors per particle.
        viscosity : float or tensor
            Dynamic viscosity of the fluid.
        t_idx : torch.Tensor, optional
            Precomputed target indices for nearfield pair interactions.
        s_idx : torch.Tensor, optional
            Precomputed source indices for nearfield pair interactions.
        """
        _ = orientations  # ignored for spheres
        assert self.shape == "sphere", "Currently only sphere shape is supported."
        if (t_idx is None) ^ (s_idx is None):
            raise ValueError("Both t_idx and s_idx must be provided together.")

        N = positions.shape[0]
        assert N > 1, "Just don't do single particle calls here."

        positions = _as_float_tensor(positions, self.device).contiguous()
        force_t = _as_float_tensor(force, self.device).contiguous()

        # If nearfield not provided, compute them here first
        if t_idx is None:
            with torch.no_grad():
                t_idx, s_idx = self.get_neighbor_pairs(positions)

        # Now compute edges for far-field interactions
        if self.far_field is not None:
            with torch.no_grad():
                mask_offdiag = ~torch.eye(N, dtype=torch.bool, device=self.device)
                mask_offdiag[t_idx, s_idx] = False
                far_t_idx, far_s_idx = torch.nonzero(mask_offdiag, as_tuple=True)

        # Remove before benchmarking
        # Assert no overlap between near and far indices 
        if False:
            near_set = set((int(t.item()), int(s.item())) for t, s in zip(t_idx, s_idx))
            
            if self.far_field is not None:
                far_set = set((int(t.item()), int(s.item())) for t, s in zip(far_t_idx, far_s_idx))
                assert near_set.isdisjoint(far_set), "Near and far field index sets overlap"
                
                # and their union is full (except diagonal) when far field eval is requested
                full_set = set((i, j) for i in range(N) for j in range(N) if i != j)
                assert near_set.union(far_set) == full_set, "Near and far field index sets do not cover all pairs"


        v_self = self._self_velocity(force_t, viscosity)

        t_idx_rpy = None 
        s_idx_rpy = None

        if self.near_field == "rpy" or self.far_field == "rpy":
            if self.near_field == "rpy" and self.far_field == "rpy":
                t_idx_rpy = torch.cat([t_idx, far_t_idx], dim=0)
                s_idx_rpy = torch.cat([s_idx, far_s_idx], dim=0)
            elif self.near_field == "rpy":
                t_idx_rpy = t_idx
                s_idx_rpy = s_idx
            elif self.far_field == "rpy":
                t_idx_rpy = far_t_idx
                s_idx_rpy = far_s_idx

        assert self.far_field != "nn", "Far field NN not supported in gpu_mob_2b.NNMobTorch"
        
        t_idx_nn = None
        s_idx_nn = None
        if self.near_field == "nn":
            t_idx_nn = t_idx
            s_idx_nn = s_idx


        # IMPORTANT: Order matters for angular terms
        # RPY: pos(target) - pos(source)
        # NN: pos(source) - pos(target). This is to match training data convention.

        velocities = torch.zeros_like(force_t)

        if t_idx_rpy is not None:
            print("no of RPY interactions:", t_idx_rpy.numel())
            torch.cuda.synchronize()
            start = time.perf_counter()
            if self.rpy_backend == "warp" and self.far_field is None:
                velocities += self._rpy_velocity_warp(positions, t_idx_rpy, s_idx_rpy, force_t, viscosity)
            else:
                rel_rpy = positions[t_idx_rpy] - positions[s_idx_rpy]
                src_wrench = force_t[s_idx_rpy]
                vel_rpy = self._rpy_velocity_compiled(rel_rpy, src_wrench, viscosity)
                velocities.index_add_(0, t_idx_rpy, vel_rpy)
            torch.cuda.synchronize()
            end = time.perf_counter()
            #print(f"RPY kernel execution time: {(end - start)*1000:.6f} ms")
            #print("rpy mean:", vel_rpy.mean(dim=0))

        if t_idx_nn is not None:
            print("no of NN interactions:", t_idx_nn.numel())
            torch.cuda.synchronize()
            start = time.perf_counter()
            velocities += self._two_body_velocity(
                positions, t_idx_nn, s_idx_nn, force_t, viscosity)
            torch.cuda.synchronize()
            end = time.perf_counter()
            #print(f"NN kernel execution time: {(end - start)*1000:.6f} ms")
            #print("nn mean:", velocities.mean(dim=0))

        result = v_self + velocities
        return result


from src.mob_op_2b_combined import NNMob
from src.mob_op_2b_combined import check_against_ref 

def check_against_ref_gpu(mob, path, print_stuff=False):
    # Load the reference data
    viscosity = 1.0
    dev = torch.device("cuda")
    df = pd.read_csv(path, float_precision="high",
                        header=0, index_col=False)

    numParticles = df.shape[0]    
    positions = df[["x","y","z"]].values
    orientations = df[["q_x","q_y","q_z","q_w"]].values
    forces = df[["f_x","f_y","f_z","t_x","t_y","t_z"]].values
    velocity = df[["v_x","v_y","v_z","w_x","w_y","w_z"]].values

    positions_t = _as_float_tensor(positions, dev)
    orientations_t = _as_float_tensor(orientations, dev)
    force_t = _as_float_tensor(forces, dev)
    v = mob.apply(positions_t, orientations_t, force_t, viscosity).cpu().numpy()
    
    np.set_printoptions(precision=5, suppress=True)

    lin_avg_rmse = 0
    ang_avg_rmse = 0
    for i in range(numParticles):
        lin_rmse = np.sqrt(np.mean((v[i, :3] - velocity[i, :3])**2))
        ang_rmse = np.sqrt(np.mean((v[i, 3:] - velocity[i, 3:])**2))
        if print_stuff:
            print(i)
            print(f"linear: {v[i, :3]} {velocity[i, :3]} {lin_rmse:.4f}")
            print(f"angular: {v[i, 3:]} {velocity[i, 3:]} {ang_rmse:.4f}")

        lin_avg_rmse += lin_rmse
        ang_avg_rmse += ang_rmse

    lin_avg_rmse /= numParticles
    ang_avg_rmse /= numParticles
    print(f"Avg linear RMSE: {lin_avg_rmse:.4f}")
    print(f"Avg angular RMSE: {ang_avg_rmse:.4f}")

    err_2b = np.linalg.norm(velocity - v, axis=1).mean()
    print(f"Avg 2-norm error: {err_2b:.4f}")
    return positions

def accuracy_test():
    shape = "sphere"
    self_path = "data/models/self_interaction_model.pt"
    two_body_wt = "data/models/combined_2body.wt"
    two_body_script = "data/models/two_body_combined_model.pt"

    just_rpy = False

    mob = NNMobTorch(shape, self_path, two_body_wt,
                     near_field="nn", far_field="rpy")

    mob_cpu = NNMob(shape, self_path, two_body_script,
                    nn_only=False, rpy_only=just_rpy)

    # max dist between spheres in the following is 12.78, something 
    # the model not trained to handle on nn_only mode
    for d in ["0.1", "0.2", "0.5", "1.0", "2.0", "3.0"]:
        print(f"---- Testing configuration with {d=} ----")
        path = f"tmp/reference_sphere_{d}.csv"
        print("GPU result:")
        config = check_against_ref_gpu(mob, path)
        print()
        print("CPU result:")
        check_against_ref(mob_cpu, path)
        print("--------------------------------------------------\n\n")


def profile_apply(
    path: str = "tmp/uniform_sphere_0.1_1600.csv",
    trace_dir: str = "tmp/profiler/2b_apply",
    wait_steps: int = 2,
    warmup_steps: int = 3,
    active_steps: int = 6,
) -> None:
    """Capture per-op timings for get_nbody_velocity using torch.profiler."""
    os.makedirs(trace_dir, exist_ok=True)

    df = pd.read_csv(path, float_precision="high")
    positions = df[["x", "y", "z"]].to_numpy(dtype=np.float32, copy=True)
    orientations = df[["q_x", "q_y", "q_z", "q_w"]].to_numpy(dtype=np.float32, copy=True)
    positions = np.ascontiguousarray(positions)
    orientations = np.ascontiguousarray(orientations)
    force = np.random.RandomState(2024).randn(positions.shape[0], 6).astype(np.float32)

    positions = torch.as_tensor(positions, dtype=torch.float32, device="cuda")
    orientations = torch.as_tensor(orientations, dtype=torch.float32, device="cuda")
    force = torch.as_tensor(force, dtype=torch.float32, device="cuda")

    shape = "sphere"
    self_path = "data/models/self_interaction_model.pt"
    two_body = "data/models/combined_2body.wt"
    mob_gpu = NNMobTorch(shape, self_path, two_body,
                         near_field="nn", far_field="rpy")

    # Warm-up outside profiler to stabilize kernels
    for _ in range(3):
        _ = mob_gpu.apply(positions, orientations, force, viscosity=1.0)
    torch.cuda.synchronize()

    activities = [profiler.ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(profiler.ProfilerActivity.CUDA)

    schedule = profiler.schedule(wait=wait_steps, warmup=warmup_steps, active=active_steps, repeat=1)
    total_steps = wait_steps + warmup_steps + active_steps

    trace_handler = profiler.tensorboard_trace_handler(trace_dir, use_gzip=True)
    with profiler.profile(
        activities=activities,
        schedule=schedule,
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
        with_flops=True,
        on_trace_ready=trace_handler,
    ) as prof:
        for _ in range(total_steps):
            _ = mob_gpu.apply(positions, orientations, force, viscosity=1.0)
            torch.cuda.synchronize()
            prof.step()

    sort_key = "cuda_time_total" 
    print(
        prof.key_averages(group_by_input_shape=True).table(
            sort_by=sort_key,
            row_limit=60,
        )
    )


def perftest():
    path = "tmp/uniform_sphere_0.1_1600.csv"
    df = pd.read_csv(path, float_precision="high")
    positions = df[["x", "y", "z"]].to_numpy(dtype=np.float32, copy=True)
    orientations = df[["q_x", "q_y", "q_z", "q_w"]].to_numpy(dtype=np.float32, copy=True)
    positions = np.ascontiguousarray(positions)
    orientations = np.ascontiguousarray(orientations)
    force = np.random.RandomState(2024).randn(positions.shape[0], 6).astype(np.float32)

    positions = torch.as_tensor(positions, dtype=torch.float32, device="cuda")
    orientations = torch.as_tensor(orientations, dtype=torch.float32, device="cuda")
    force = torch.as_tensor(force, dtype=torch.float32, device="cuda")


    shape = "sphere"
    self_path = "data/models/self_interaction_model.pt"
    two_body = "data/models/combined_2body.wt"

    just_rpy = False

    mob = NNMobTorch(shape, self_path, two_body,
                     near_field="nn", far_field="rpy", switch_dist=6.0)

    dev = torch.device("cuda")
    for i in range(4):
        v = mob.apply(positions, orientations, force, viscosity=1.0)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    v = mob.apply(positions, orientations, force, viscosity=1.0)
    end.record()
    torch.cuda.synchronize()
    print(f"GPU Time: {start.elapsed_time(end)} ms")



if __name__ == "__main__":
    accuracy_test()
    #perftest()
    #profile_apply()