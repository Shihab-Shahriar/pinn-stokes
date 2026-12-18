"""Batched MFS for spheres of different radii with a resolution that follows the radius.

src/mfs_batched.BatchedMFS(radii=...) scales one unit template per sphere, so a sphere of radius a has node
spacing a*h: against the exact two-sphere solution (src/poly/exact_two_sphere_poly.py) that loses two digits per
factor ~3 in size ratio.  Here every sphere gets a template with N ~ n0 * a^2 nodes (Fibonacci lattices; sources
on an inner sphere 2.3 node spacings below the surface), i.e. the same absolute node spacing on every sphere.
Radii are binned into template classes (geometric bins, the class of a bin is sized for its upper edge), each
with its own pseudo-inverse (cached under tmp/poly_templates/).

Layout: as BatchedMFS, with S (3 M_max, LD) and W (3 N_max, LD) zero-padded per particle.  The Triton kernel
(fp32, pseudo-inverse applied in fp64) takes per-particle node/source offsets and counts.

    mfs = HetMFS(n0=234, backend="triton32")
    M, info = mfs.solve_mobility_matrix(pos, radii=a)          # (6P, 6P), [U; Omega]_t = sum_s M_ts [F; T]_s
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import triton
import triton.language as tl

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.mfs_batched import BatchedMFS, _Ctx, INV_8PI  # noqa: E402

CACHE = Path(os.environ.get("POLY_TEMPLATE_DIR", ROOT / "tmp" / "poly_templates"))   # ~30 GB for ratio 8 at n0 = 234
DEPTH = 2.3            # source-sphere depth in node spacings
M_OVER_N = 0.87


def fibonacci_sphere(n: int) -> np.ndarray:
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    phi = i * math.pi * (3 - math.sqrt(5))
    r = np.sqrt(1 - z * z)
    return np.column_stack([r * np.cos(phi), r * np.sin(phi), z])


def build_B(b: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Vectorised src/mfs_utils.build_B (x0 = 0)."""
    N, M = len(b), len(s)
    A = np.empty((3 * N, 3 * M))
    for i0 in range(0, N, 256):                         # chunked: the (N, M, 3, 3) temporary is large
        r = b[i0:i0 + 256, None, :] - s[None, :, :]
        rn = np.linalg.norm(r, axis=-1)
        G = (np.eye(3)[None, None] / rn[..., None, None] + r[..., :, None] * r[..., None, :] / rn[..., None, None] ** 3) / (8 * np.pi)
        A[3 * i0:3 * (i0 + len(r))] = G.transpose(0, 2, 1, 3).reshape(3 * len(r), 3 * M)

    def S(w):
        o = np.zeros((len(w), 3, 3))
        o[:, 0, 1], o[:, 0, 2], o[:, 1, 0], o[:, 1, 2], o[:, 2, 0], o[:, 2, 1] = -w[:, 2], w[:, 1], w[:, 2], -w[:, 0], -w[:, 1], w[:, 0]
        return o
    B = np.zeros((3 * N + 6, 3 * M + 6))
    B[:3 * N, :3 * M] = A
    B[:3 * N, 3 * M:3 * M + 3] = -np.tile(np.eye(3), (N, 1))
    B[:3 * N, 3 * M + 3:] = S(b).reshape(3 * N, 3)
    B[3 * N:3 * N + 3, :3 * M] = np.tile(np.eye(3), (1, M))
    B[3 * N + 3:, :3 * M] = S(s).transpose(1, 0, 2).reshape(3, 3 * M)
    return B


QR_ABOVE_N = int(os.environ.get("POLY_TEMPLATE_QR_ABOVE_N", "8000"))


def pinv_gpu(Bt: torch.Tensor, N: int) -> np.ndarray:
    """Pseudo-inverse of the template matrix on the GPU.  Up to QR_ABOVE_N nodes: torch.linalg.pinv (cusolver's
    Jacobi SVD).  That routine cannot size its workspace for larger matrices (it worked at N = 7488 and failed
    at N = 10590, a 31776 x 27651 matrix: CUSOLVER_STATUS_INVALID_VALUE in gesvdj_bufferSize), so those use
    B+ = R^-1 Q^T from a QR factorisation.  The two are the same matrix here: B has full column rank, with a
    condition number of about 1e7 at every N (the source depth follows the node spacing) and no singular value
    under pinv's cut-off; measured difference 1e-10 (relative, Frobenius) for N = 234 ... 1872."""
    Bg = Bt.cuda()
    if N <= QR_ABOVE_N:
        P = torch.linalg.pinv(Bg)
        del Bg
    else:
        Q, R = torch.linalg.qr(Bg, mode="reduced")
        del Bg
        P = torch.linalg.solve_triangular(R, Q.mT, upper=True)
        del Q, R
    out = P.cpu().numpy()
    del P
    torch.cuda.empty_cache()
    return out


def make_template(N: int):
    """(b (N,3), s (M,3), B_inv) for a unit sphere with N boundary nodes; cached on disk."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"fib_N{N}.npz"
    if f.exists():
        z = np.load(f)
        return z["b"], z["s"], z["B_inv"]
    h = math.sqrt(4 * math.pi / N)
    M = int(round(M_OVER_N * N))
    b = fibonacci_sphere(N)
    s = fibonacci_sphere(M) * max(0.2, 1 - DEPTH * h)
    Bt = torch.as_tensor(build_B(b, s), dtype=torch.float64)
    cpu_only = os.environ.get("POLY_TEMPLATE_CPU") == "1"   # CPU SVD, nothing written (shared GPU / full disk)
    gpu_max = int(os.environ.get("POLY_TEMPLATE_GPU_MAX_N", "3800"))   # GPU SVD fits 8 GB up to N ~ 3800; a size
    # ratio of 8 at n0 = 234 needs N = 14976 (B is 14 GB in fp64): set this on a large card, the CPU SVD takes hours
    if 1500 < N <= gpu_max and torch.cuda.is_available() and not cpu_only:
        B_inv = pinv_gpu(Bt, N)
    else:
        B_inv = torch.linalg.pinv(Bt).numpy()
    # every new template states how well it inverts B (a few hundred rows of B+ B - I)
    rows = np.unique(np.linspace(0, B_inv.shape[0] - 1, 300).astype(int))
    PB = B_inv[rows] @ Bt.numpy()
    PB[np.arange(len(rows)), rows] -= 1.0
    resid = float(np.abs(PB).max())
    print(f"[template] N {N}: B {tuple(Bt.shape)}, |B+ B - I| <= {resid:.1e} on {len(rows)} rows", flush=True)
    del Bt
    if not cpu_only:
        tmp = f.with_name(f"{f.stem}.{os.getpid()}.tmp.npz")      # concurrent jobs: never a half-written cache file
        np.savez(tmp, b=b, s=s, B_inv=B_inv)
        os.replace(tmp, f)
    return b, s, B_inv


@triton.autotune(configs=[triton.Config({"BN": bn, "BM": bm, "BR": br}, num_warps=w, num_stages=st)
                          for bn, bm, br, w in [(64, 32, 32, 8), (32, 32, 32, 4), (64, 32, 64, 8), (32, 32, 64, 4), (64, 16, 32, 4)]
                          for st in (1, 2)], key=["NMAX", "MMAX"])
@triton.jit
def oseen_het_kernel(b_ptr, s_ptr, c_ptr, a_ptr, boff_ptr, bn_ptr, soff_ptr, sm_ptr, sys_start_ptr, sys_end_ptr,
                     S_ptr, W_ptr, NMAX, MMAX, R, LD, BN: tl.constexpr, BM: tl.constexpr, BR: tl.constexpr):
    p = tl.program_id(0)
    tn = tl.program_id(1)
    tr = tl.program_id(2)
    Np = tl.load(bn_ptr + p)
    bo = tl.load(boff_ptr + p)
    offs_n = tn * BN + tl.arange(0, BN)
    mask_n = offs_n < Np
    offs_r = tr * BR + tl.arange(0, BR)
    mask_r = offs_r < R
    offs_m0 = tl.arange(0, BM)
    ap = tl.load(a_ptr + p)
    bx = tl.load(b_ptr + (bo + offs_n) * 3 + 0, mask=mask_n, other=0.0) * ap
    by = tl.load(b_ptr + (bo + offs_n) * 3 + 1, mask=mask_n, other=0.0) * ap
    bz = tl.load(b_ptr + (bo + offs_n) * 3 + 2, mask=mask_n, other=0.0) * ap
    cpx = tl.load(c_ptr + p * 3 + 0)
    cpy = tl.load(c_ptr + p * 3 + 1)
    cpz = tl.load(c_ptr + p * 3 + 2)
    acc_x = tl.zeros([BN, BR], dtype=tl.float32)
    acc_y = tl.zeros([BN, BR], dtype=tl.float32)
    acc_z = tl.zeros([BN, BR], dtype=tl.float32)
    q0 = tl.load(sys_start_ptr + p)
    q1 = tl.load(sys_end_ptr + p)
    active = (tn * BN < Np).to(tl.int32)
    q1 = q0 + (q1 - q0) * active                 # node tiles past this sphere's template do no work
    for q in range(q0, q1):
        wq = (q != p).to(tl.float32)
        aq = tl.load(a_ptr + q)
        so = tl.load(soff_ptr + q)
        Mq = tl.load(sm_ptr + q)
        dx = (cpx - tl.load(c_ptr + q * 3 + 0)).to(tl.float32)
        dy = (cpy - tl.load(c_ptr + q * 3 + 1)).to(tl.float32)
        dz = (cpz - tl.load(c_ptr + q * 3 + 2)).to(tl.float32)
        bqx = bx + dx
        bqy = by + dy
        bqz = bz + dz
        px = tl.zeros([BN, BR], dtype=tl.float32)
        py = tl.zeros([BN, BR], dtype=tl.float32)
        pz = tl.zeros([BN, BR], dtype=tl.float32)
        for m0 in range(0, Mq, BM):
            offs_m = m0 + offs_m0
            mask_m = offs_m < Mq
            sx = tl.load(s_ptr + (so + offs_m) * 3 + 0, mask=mask_m, other=0.0) * aq
            sy = tl.load(s_ptr + (so + offs_m) * 3 + 1, mask=mask_m, other=0.0) * aq
            sz = tl.load(s_ptr + (so + offs_m) * 3 + 2, mask=mask_m, other=0.0) * aq
            rx = bqx[:, None] - sx[None, :]
            ry = bqy[:, None] - sy[None, :]
            rz = bqz[:, None] - sz[None, :]
            inv_r = tl.rsqrt(rx * rx + ry * ry + rz * rz)
            inv_r3 = inv_r * inv_r * inv_r
            Sbase = S_ptr + (offs_m[:, None] * 3) * LD + q * R + offs_r[None, :]
            mS = mask_m[:, None] & mask_r[None, :]
            Sx = tl.load(Sbase, mask=mS, other=0.0) * wq
            Sy = tl.load(Sbase + LD, mask=mS, other=0.0) * wq
            Sz = tl.load(Sbase + 2 * LD, mask=mS, other=0.0) * wq
            px = tl.dot(inv_r + rx * rx * inv_r3, Sx, px, input_precision="ieee")
            py = tl.dot(inv_r + ry * ry * inv_r3, Sy, py, input_precision="ieee")
            pz = tl.dot(inv_r + rz * rz * inv_r3, Sz, pz, input_precision="ieee")
            g = rx * ry * inv_r3
            px = tl.dot(g, Sy, px, input_precision="ieee")
            py = tl.dot(g, Sx, py, input_precision="ieee")
            g = rx * rz * inv_r3
            px = tl.dot(g, Sz, px, input_precision="ieee")
            pz = tl.dot(g, Sx, pz, input_precision="ieee")
            g = ry * rz * inv_r3
            py = tl.dot(g, Sz, py, input_precision="ieee")
            pz = tl.dot(g, Sy, pz, input_precision="ieee")
        acc_x += px
        acc_y += py
        acc_z += pz
    Wbase = W_ptr + (offs_n[:, None] * 3) * LD + p * R + offs_r[None, :]
    mW = mask_n[:, None] & mask_r[None, :]
    tl.store(Wbase, acc_x * 0.039788735772973836, mask=mW)
    tl.store(Wbase + LD, acc_y * 0.039788735772973836, mask=mW)
    tl.store(Wbase + 2 * LD, acc_z * 0.039788735772973836, mask=mW)


class HetMFS(BatchedMFS):
    def __init__(self, n0: int = 234, a_max: float = 4.0, bins_per_octave: int = 4, backend: str = "triton32",
                 device="cuda", **kw):
        """n0: boundary nodes of a unit-radius sphere (234 = the 'fine' template's resolution).  Template classes:
        radius bins with edges 2^(k / bins_per_octave), k = 0..; radii <= 1 use class 0 (N = n0)."""
        super().__init__(acc="coarse", device=device, backend=backend, **kw)   # base template unused below
        self.n0 = n0
        self.bpo = bins_per_octave
        ncls = int(math.ceil(self.bpo * math.log2(a_max) - 1e-9)) + 1
        self.cls_N, self.cls_M = [], []
        self.Kf_c, self.Kv_c, self.C_c = [], [], []
        ball, sall = [], []
        dev = self.device
        for k in range(ncls):
            N = int(round(n0 * 4.0 ** (k / self.bpo)))
            b, s, B_inv = make_template(N)
            N3, M3 = 3 * len(b), 3 * len(s)
            self.cls_N.append(len(b)); self.cls_M.append(len(s))
            t64 = lambda x: torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float64, device=dev)  # noqa: E731
            self.Kf_c.append(t64(B_inv[:M3, :N3]))
            self.Kv_c.append(t64(B_inv[M3:, :N3]))
            self.C_c.append(t64(B_inv[:, N3:]))
            del B_inv
            ball.append(b); sall.append(s)
        self.N, self.M = max(self.cls_N), max(self.cls_M)
        self.boff = np.concatenate([[0], np.cumsum(self.cls_N)[:-1]])
        self.soff = np.concatenate([[0], np.cumsum(self.cls_M)[:-1]])
        self.ball64 = torch.as_tensor(np.concatenate(ball), dtype=torch.float64, device=dev).contiguous()
        self.sall64 = torch.as_tensor(np.concatenate(sall), dtype=torch.float64, device=dev).contiguous()
        self.ball32, self.sall32 = self.ball64.float().contiguous(), self.sall64.float().contiguous()

    def solve(self, positions, forces, *, radii=None, **kw):
        # pad only to the largest template present in this batch (the Krylov vectors are (3 N, LD))
        self.set_padding(radii if isinstance(radii, (list, tuple)) else [radii])
        return super().solve(positions, forces, radii=radii, **kw)

    def set_padding(self, radii_list):
        kmax = int(max(self.class_of(np.asarray(r, dtype=np.float64)).max() for r in radii_list))
        self.N, self.M = self.cls_N[kmax], self.cls_M[kmax]

    def class_of(self, a: np.ndarray) -> np.ndarray:
        k = np.ceil(self.bpo * np.log2(np.maximum(a, 1.0)) - 1e-9).astype(np.int64)
        assert k.max() < len(self.cls_N), f"radius {a.max()} above a_max"
        return k

    def _make_ctx(self, positions_list: List[np.ndarray], R: int, radii_list=None) -> _Ctx:
        assert radii_list is not None, "HetMFS needs radii"
        ctx = super()._make_ctx(positions_list, R, radii_list)
        dev = self.device
        cls = self.class_of(ctx.a64.cpu().numpy())
        i32 = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.int32, device=dev).contiguous()  # noqa: E731
        ctx.cls = cls
        ctx.p_bn, ctx.p_sm = i32(np.asarray(self.cls_N)[cls]), i32(np.asarray(self.cls_M)[cls])
        ctx.p_boff, ctx.p_soff = i32(self.boff[cls]), i32(self.soff[cls])
        col_cls = torch.as_tensor(np.repeat(cls, R), device=dev)
        ctx.cols = [torch.nonzero(col_cls == k).flatten() for k in range(len(self.cls_N))]
        return ctx

    # ---- per-class pseudo-inverse pieces
    def _isolated(self, FT: torch.Tensor, ctx: _Ctx) -> torch.Tensor:
        X0 = torch.zeros((3 * self.M + 6, ctx.LD), dtype=torch.float64, device=self.device)
        FTs = torch.cat([FT[:3] / ctx.col_a, FT[3:] / ctx.col_a ** 2], 0)
        for k, cols in enumerate(ctx.cols):
            if len(cols) == 0:
                continue
            x = self.C_c[k] @ FTs[:, cols]
            M3 = 3 * self.cls_M[k]
            a = ctx.col_a[cols]
            X0[:M3, cols] = x[:M3] * a
            X0[3 * self.M:3 * self.M + 3, cols] = x[M3:M3 + 3]
            X0[3 * self.M + 3:, cols] = x[M3 + 3:] / a
        return X0

    def apply_Kf(self, W: torch.Tensor, ctx: Optional[_Ctx] = None) -> torch.Tensor:
        S = torch.zeros((3 * self.M, ctx.LD), dtype=self.wdtype, device=self.device)
        for k, cols in enumerate(ctx.cols):
            if len(cols) == 0:
                continue
            N3, M3 = 3 * self.cls_N[k], 3 * self.cls_M[k]
            S[:M3, cols] = ((self.Kf_c[k] @ W[:N3, cols].to(torch.float64)) * ctx.col_a[cols]).to(self.wdtype)
        return S

    def _Kv(self, W: torch.Tensor, ctx: _Ctx) -> torch.Tensor:
        KV = torch.zeros((6, ctx.LD), dtype=torch.float64, device=self.device)
        for k, cols in enumerate(ctx.cols):
            if len(cols) == 0:
                continue
            x = self.Kv_c[k] @ W[:3 * self.cls_N[k], cols].to(torch.float64)
            x[3:] = x[3:] / ctx.col_a[cols]
            KV[:, cols] = x
        return KV

    # ---- Oseen operator
    def oseen_offdiag(self, S: torch.Tensor, ctx: _Ctx) -> torch.Tensor:
        if self.backend == "torch64":
            return self._oseen_het64(S, ctx)
        S32 = S.to(torch.float32).contiguous()
        W32 = torch.zeros((3 * self.N, ctx.LD), dtype=torch.float32, device=self.device)
        grid = lambda meta: (ctx.P_tot, triton.cdiv(self.N, meta["BN"]), triton.cdiv(ctx.R, meta["BR"]))  # noqa: E731
        oseen_het_kernel[grid](self.ball32, self.sall32, ctx.c64, ctx.a32, ctx.p_boff, ctx.p_bn, ctx.p_soff, ctx.p_sm,
                               ctx.sys_start, ctx.sys_end, S32, W32, self.N, self.M, ctx.R, ctx.LD)
        return W32

    def _oseen_het64(self, S: torch.Tensor, ctx: _Ctx) -> torch.Tensor:
        S = S.to(torch.float64)
        R, P_c = ctx.R, ctx.P_c
        W = torch.zeros((3 * self.N, ctx.LD), dtype=torch.float64, device=self.device)
        I3 = self._I3_64
        for c in range(ctx.n_sys):
            base = c * P_c
            for pl in range(P_c):
                p = base + pl
                kp = ctx.cls[p]
                bp = self.ball64[self.boff[kp]:self.boff[kp] + self.cls_N[kp]] * ctx.a64[p] + ctx.c64[p]
                acc = torch.zeros((3 * self.cls_N[kp], R), dtype=torch.float64, device=self.device)
                for ql in range(P_c):
                    q = base + ql
                    if q == p:
                        continue
                    kq = ctx.cls[q]
                    Mq = self.cls_M[kq]
                    sq = self.sall64[self.soff[kq]:self.soff[kq] + Mq] * ctx.a64[q] + ctx.c64[q]
                    r = bp[:, None, :] - sq[None, :, :]
                    inv = 1.0 / torch.linalg.norm(r, dim=-1)
                    G = inv[..., None, None] * I3 + (r[..., :, None] * r[..., None, :]) * (inv ** 3)[..., None, None]
                    Gm = G.permute(0, 2, 1, 3).reshape(3 * len(bp), 3 * Mq)
                    acc += Gm @ S[:3 * Mq, q * R:(q + 1) * R]
                W[:3 * self.cls_N[kp], p * R:(p + 1) * R] = acc * INV_8PI
        return W
