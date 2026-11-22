"""Moments-based n-body pair correction for spheres of different radii, and the dense operator used to score it.

The monodisperse model (src/nbody_moments.py, MultiBodyMoments v3) is extended in four places; with all radii
equal every one of them reduces to the monodisperse definition.

1. Units.  Every length of a pair (t, s) is measured in abar = (a_t + a_s) / 2; the predicted block B is
   dimensionless, Delta M_ts = (sig sig^T) * B / (6 pi), sig = [abar^-1/2 x3, abar^-3/2 x3].
2. Neighbour bands.  A neighbour k enters the 8 unit-width tent bands at
   rho_k = (|x_k - mid| - a_k) / abar + 1, the distance from the pair midpoint to the neighbour's *surface*
   plus one unit (= the centre distance when a_k = abar).  Selection: rho_k <= r_c = 8.
3. Neighbour weights (channels).  With q = a_k / abar: "one" w = 1 (the monodisperse count), "sat1"
   w = 2q/(1+q), "sat3" w = 2 q^3 / (1 + q^3) (a force-free neighbour scatters with a stresslet ~ a_k^3; a
   neighbour much larger than the pair acts like a wall and saturates).  All are 1 at q = 1.
4. Swap symmetry.  Reciprocity needs B(-z, -beta) = B(z, beta)^T with beta = (a_s - a_t) / (a_s + a_t).  The
   monodisperse bases have T(-z) = T(z)^T with swap-even coefficients; a beta-odd part needs the opposite
   parity as well.  Here the MLP sees beta and the swap-odd invariants z.v_a, z'Q_a v_a, the basis set holds
   both parities (TT/RR: I, zz' + per band {Q, S(zz'Q), Alt(zz'Q), Alt(z v'), S(z v'), (z.v) I, (z.v) zz'};
   TR and RT separately: E(z) + per band {E(Qz), S(z (z x v)'), E(v), (z.v) E(z), [E(z), Q]}), and the block is
   symmetrised explicitly: B = (f(z, beta) + f(-z, -beta)^T) / 2, two MLP evaluations per unordered pair.

Pair row (fp32): [z(3) | s = d/abar | beta | abar | per channel: s_a(8), v_a(24), Q_a(72)], z = (x_t - x_s)/d.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import List, Tuple

import torch
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import nbody_moments as nbm  # noqa: E402
from src.poly.models import TwoBodyPoly, rpy_cross, self_mobility  # noqa: E402

NB = 8
PAIR_CUT = 8.0
NBR_CUT = 8.0
CHANNELS = ("one", "sat1", "sat3")
OFF = 6
CH_W = 13 * NB
ROW = OFF + len(CHANNELS) * CH_W
MEAN_S = 5.0


def channel_weights(q: Tensor) -> Tensor:
    """[..., 3] neighbour weights for q = a_k / abar."""
    q3 = q**3
    return torch.stack([torch.ones_like(q), 2 * q / (1 + q), 2 * q3 / (1 + q3)], -1)


def select_pairs(pos: Tensor, a: Tensor, pair_cut: float = PAIR_CUT) -> Tuple[Tensor, Tensor]:
    d = torch.cdist(pos, pos)
    s = d / (0.5 * (a[:, None] + a[None, :]))
    i, j = torch.nonzero(torch.triu(s <= pair_cut, diagonal=1), as_tuple=True)
    return i, j


def pair_rows(pos: Tensor, a: Tensor, i: Tensor, j: Tensor, nbr_cut: float = NBR_CUT, centre_bands: bool = False) -> Tensor:
    """Feature rows (n_pairs, ROW) for the unordered pairs (t = i, s = j) of one configuration.
    centre_bands: bands on the centre distance / abar instead of the surface-shifted rho (ablation)."""
    P = pos.shape[0]
    abar = 0.5 * (a[i] + a[j])
    dvec = pos[i] - pos[j]
    d = dvec.norm(dim=-1)
    z = dvec / d[:, None]
    mid = 0.5 * (pos[i] + pos[j])
    r = pos[None, :, :] - mid[:, None, :]                               # (n, P, 3)
    rn = r.norm(dim=-1)
    rho = rn / abar[:, None] if centre_bands else (rn - a[None, :]) / abar[:, None] + 1.0
    idx = torch.arange(P, device=pos.device)
    mask = (rho <= nbr_cut) & (idx[None, :] != i[:, None]) & (idx[None, :] != j[:, None])
    rh = r / rn.clamp_min(1e-9)[..., None]
    W = nbm.band_weights(rho) * mask[..., None].to(pos.dtype)             # (n, P, 8)
    cw = channel_weights(a[None, :] / abar[:, None])                      # (n, P, C)
    Wc = W[:, :, None, :] * cw[..., None]                                 # (n, P, C, 8)
    s_a = Wc.sum(1)                                                       # (n, C, 8)
    v = torch.einsum('pkca,pki->pcai', Wc, rh)
    Q = torch.einsum('pkca,pki,pkj->pcaij', Wc, rh, rh)
    Q = Q - (s_a / 3.0)[..., None, None] * torch.eye(3, device=pos.device, dtype=pos.dtype)
    n = len(i)
    ch = torch.cat([s_a, v.reshape(n, len(CHANNELS), 3 * NB), Q.reshape(n, len(CHANNELS), 9 * NB)], 2)
    beta = (a[j] - a[i]) / (a[j] + a[i])
    return torch.cat([z, (d / abar)[:, None], beta[:, None], abar[:, None], ch.reshape(n, -1)], 1)


def _unpack(X: Tensor, channels: List[int]):
    n = X.shape[0]
    z, s, beta = X[:, :3], X[:, 3], X[:, 4]
    ss, vs, Qs = [], [], []
    for c in channels:
        blk = X[:, OFF + c * CH_W:OFF + (c + 1) * CH_W]
        ss.append(blk[:, :NB]); vs.append(blk[:, NB:4 * NB].reshape(n, NB, 3)); Qs.append(blk[:, 4 * NB:].reshape(n, NB, 3, 3))
    return z, s, beta, torch.cat(ss, 1), torch.cat(vs, 1), torch.cat(Qs, 1)     # bands of all channels side by side


def invariants(z: Tensor, s: Tensor, v: Tensor, Q: Tensor) -> Tensor:
    """11 per band: the 9 swap-even ones of nbody_moments.invariants + the swap-odd z.v, z'Qv."""
    n, nb = s.shape
    z1 = z[:, None, :]
    zv = (v * z1).sum(-1)
    Qz = torch.einsum('paij,pj->pai', Q, z)
    zQz = (Qz * z1).sum(-1)
    trQ2 = (Q * Q).sum((-1, -2))
    trQ3 = torch.einsum('paij,pajk,paki->pa', Q, Q, Q)
    Qv = torch.einsum('paij,paj->pai', Q, v)
    vQv = (v * Qv).sum(-1)
    zQv = (Qv * z1).sum(-1)
    return torch.stack([s, (v * v).sum(-1), zv * zv, zQz, (Qz * Qz).sum(-1), trQ2, trQ3, vQv, zv * zQv, zv, zQv], 1).reshape(n, 11 * nb)


def bases(z: Tensor, v: Tensor, Q: Tensor) -> Tuple[Tensor, Tensor]:
    """tt (n, 2 + 7 nb, 3, 3), tr (n, 1 + 5 nb, 3, 3): both swap parities (module docstring)."""
    n, nb = v.shape[0], v.shape[1]
    I3 = torch.eye(3, device=z.device, dtype=z.dtype).expand(n, 3, 3)
    zz = z[:, :, None] * z[:, None, :]
    z1 = z[:, None, :]
    zv = (v * z1).sum(-1)[..., None, None]
    zzQ = torch.einsum('pij,pajk->paik', zz, Q)
    zvT = z[:, None, :, None] * v[:, :, None, :]
    Qz = torch.einsum('paij,pj->pai', Q, z)
    zxv = torch.cross(z1.expand_as(v), v, dim=-1)
    z_zxv = z[:, None, :, None] * zxv[:, :, None, :]
    Ez = nbm.skew(z)
    Ez1 = Ez[:, None]
    per_tt = [Q, nbm.sym(zzQ), nbm.alt(zzQ), nbm.alt(zvT), nbm.sym(zvT), zv * I3[:, None], zv * zz[:, None]]
    tt = torch.cat([I3[:, None], zz[:, None], torch.stack(per_tt, 2).reshape(n, 7 * nb, 3, 3)], 1)
    per_tr = [nbm.skew(Qz), nbm.sym(z_zxv), nbm.skew(v), zv * Ez1, torch.matmul(Ez1, Q) - torch.matmul(Q, Ez1)]
    tr = torch.cat([Ez1, torch.stack(per_tr, 2).reshape(n, 5 * nb, 3, 3)], 1)
    return tt, tr


class PolyMoments(nn.Module):
    def __init__(self, channels=("sat1", "sat3"), hidden=(128, 64, 128, 64), use_beta: bool = True):
        super().__init__()
        self.channels = [CHANNELS.index(c) for c in channels]
        nb = NB * len(self.channels)
        self.use_beta = use_beta
        self.n_in = 4 + 1 + 11 * nb
        self.n_tt, self.n_tr = 2 + 7 * nb, 1 + 5 * nb
        self.n_coef = 2 * self.n_tt + 2 * self.n_tr
        layers, last = [], self.n_in
        for w in hidden:
            layers += [nn.Linear(last, w), nn.Tanh()]
            last = w
        layers.append(nn.Linear(last, self.n_coef))
        self.net = nn.Sequential(*layers)
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
        self.register_buffer("in_mean", torch.zeros(self.n_in))
        self.register_buffer("in_std", torch.ones(self.n_in))
        self.register_buffer("basis_scale", torch.ones(self.n_coef))

    def _inputs(self, z, s, beta, sa, v, Q):
        dc = s - MEAN_S
        if not self.use_beta:
            beta = torch.zeros_like(beta)
        return torch.cat([torch.stack([dc, s - 2.0, dc * dc, dc**4, beta], 1), invariants(z, sa, v, Q)], 1)

    def _basis_norms(self, tt, tr):
        nt, nr = tt.pow(2).sum((-1, -2)), tr.pow(2).sum((-1, -2))
        return torch.cat([nt, nt, nr, nr], 1)

    @torch.no_grad()
    def fit_normalisation(self, X: Tensor):
        z, s, beta, sa, v, Q = _unpack(X, self.channels)
        inp = torch.cat([self._inputs(z, s, beta, sa, v, Q), self._inputs(-z, s, -beta, sa, v, Q)])
        self.in_mean.copy_(inp.mean(0)); self.in_std.copy_(inp.std(0).clamp_min(1e-6))
        if not self.use_beta:
            self.in_mean[4] = 0.0; self.in_std[4] = 1.0
        tt, tr = bases(z, v, Q)
        self.basis_scale.copy_(self._basis_norms(tt, tr).mean(0).sqrt().clamp_min(1e-6))

    def _f(self, z, s, beta, sa, v, Q):
        c = self.net((self._inputs(z, s, beta, sa, v, Q) - self.in_mean) / self.in_std) / self.basis_scale
        tt, tr = bases(z, v, Q)
        n1, n2 = self.n_tt, self.n_tr
        TT = torch.einsum('pb,pbij->pij', c[:, :n1], tt)
        RR = torch.einsum('pb,pbij->pij', c[:, n1:2 * n1], tt)
        TR = torch.einsum('pb,pbij->pij', c[:, 2 * n1:2 * n1 + n2], tr)
        RT = torch.einsum('pb,pbij->pij', c[:, 2 * n1 + n2:], tr)
        return torch.cat([torch.cat([TT, TR], 2), torch.cat([RT, RR], 2)], 1)

    def forward(self, X: Tensor) -> Tensor:
        """Dimensionless block B_ts (n, 6, 6); B_st = B_ts^T."""
        z, s, beta, sa, v, Q = _unpack(X, self.channels)
        return 0.5 * (self._f(z, s, beta, sa, v, Q) + self._f(-z, s, -beta, sa, v, Q).transpose(1, 2))


def block_scale(abar: Tensor) -> Tensor:
    """(n, 6, 6) factor: dimensional block = B * scale."""
    sig = torch.cat([abar[:, None].pow(-0.5).expand(-1, 3), abar[:, None].pow(-1.5).expand(-1, 3)], 1)
    return sig[:, :, None] * sig[:, None, :] / (6 * math.pi)


# ----------------------------------------------------------------------------- dense operator (scoring)
@torch.no_grad()
def two_body_matrix(pos: Tensor, a: Tensor, two_body: TwoBodyPoly = None, pair_cut: float = PAIR_CUT):
    """Dense grand mobility (6P, 6P) without n-body terms: isolated spheres + two-body net inside s <= pair_cut
    (self and cross blocks) + unequal-sphere RPY beyond.  two_body=None: RPY everywhere.
    Returns M, the near pairs (i, j) and their two-body cross blocks."""
    P = pos.shape[0]
    M = torch.zeros((P, 6, P, 6), dtype=pos.dtype, device=pos.device)
    ar = torch.arange(P, device=pos.device)
    M[ar, :, ar, :] = self_mobility(a)
    iu, ju = torch.triu_indices(P, P, 1, device=pos.device)
    d = (pos[iu] - pos[ju]).norm(dim=-1)
    s = d / (0.5 * (a[iu] + a[ju]))
    near = (s <= pair_cut) if two_body is not None else torch.zeros_like(s, dtype=torch.bool)
    fi, fj = iu[~near], ju[~near]
    K = rpy_cross(pos[fi] - pos[fj], a[fi], a[fj])
    M[fi, :, fj, :] = K
    M[fj, :, fi, :] = K.transpose(1, 2)
    ni, nj = iu[near], ju[near]
    Kc = None
    if len(ni):
        e = (pos[nj] - pos[ni]) / d[near][:, None]
        Ks_t, Kc, Ks_s, Kc_st = two_body.blocks(e, d[near], a[ni], a[nj])
        M[ni, :, nj, :] = Kc
        M[nj, :, ni, :] = Kc_st
        Md = torch.zeros((P, 6, 6), dtype=pos.dtype, device=pos.device)
        Md.index_add_(0, ni, Ks_t)
        Md.index_add_(0, nj, Ks_s)
        M[ar, :, ar, :] += Md
    return M.reshape(6 * P, 6 * P), ni, nj, Kc


def scale_matrix(a: Tensor) -> Tensor:
    """(6P,) S with S_i = [sqrt(6 pi a_i) x3, sqrt(8 pi a_i^3) x3]: S M S is the identity for isolated spheres."""
    return torch.cat([(6 * math.pi * a).sqrt()[:, None].expand(-1, 3), (8 * math.pi * a**3).sqrt()[:, None].expand(-1, 3)], 1).reshape(-1)
