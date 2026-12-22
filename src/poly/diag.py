"""Many-body correction to a sphere's own mobility block, for spheres of unequal radii: the unequal-sphere
version of the learned diagonal (model_archs.SelfBlockMoments, nbody_moments.self_*).  With all radii equal it
has the equal-sphere model's features, invariants and bases.

1. Units.  Lengths are measured in the sphere's own radius a_t; the predicted block B is dimensionless,
   Delta M_tt = (sig sig^T) * B / (6 pi), sig = [a_t^-1/2 x3, a_t^-3/2 x3] (nbody.block_scale(a_t)).
2. Bands.  A neighbour k enters 8 tent bands on [2, 8] at rho_k = (|x_k - x_t| - a_k) / a_t + 1: the distance
   to the neighbour's surface plus one unit (the centre distance when a_k = a_t; 2 at contact for any size).
   Selection: rho_k <= cut = 8.
3. Neighbour weights (channels), q = a_k / a_t: the pair model's (nbody.channel_weights).
4. The block is symmetric by construction: TT and RR on symmetric true-tensor bases, TR on pseudotensor bases,
   RT = TR^T.

What it corrects: M_tt minus the isolated sphere minus the two-body self terms of the pairs inside the pair
cutoff, exactly as the operator sums them (nbody.two_body_matrix), so it only goes with that two-body net and
that cutoff.

Row (fp32): [a_t | per channel: s_a(8), v_a(24), Q_a(72)].
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Tuple

import torch
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import nbody_moments as nbm  # noqa: E402
from src.poly import nbody as nb  # noqa: E402

NB = 8
CUT = 8.0
CH_W = 13 * NB
ROW = 1 + len(nb.CHANNELS) * CH_W


def self_rows(pos: Tensor, a: Tensor, t: Tensor, cut: float = CUT) -> Tensor:
    """Feature rows (n, ROW) of the spheres t of one configuration."""
    P, n = pos.shape[0], len(t)
    at = a[t]
    r = pos[None, :, :] - pos[t][:, None, :]                            # (n, P, 3)
    rn = r.norm(dim=-1)
    rho = (rn - a[None, :]) / at[:, None] + 1.0
    idx = torch.arange(P, device=pos.device)
    mask = (rho <= cut) & (idx[None, :] != t[:, None])
    rh = r / rn.clamp_min(1e-9)[..., None]
    W = nbm.self_band_weights(rho) * mask[..., None].to(pos.dtype)        # (n, P, 8)
    cw = nb.channel_weights(a[None, :] / at[:, None])                     # (n, P, C)
    Wc = W[:, :, None, :] * cw[..., None]                                 # (n, P, C, 8)
    s = Wc.sum(1)                                                         # (n, C, 8)
    v = torch.einsum('pkca,pki->pcai', Wc, rh)
    Q = torch.einsum('pkca,pki,pkj->pcaij', Wc, rh, rh)
    Q = Q - (s / 3.0)[..., None, None] * torch.eye(3, device=pos.device, dtype=pos.dtype)
    C = len(nb.CHANNELS)
    ch = torch.cat([s, v.reshape(n, C, 3 * NB), Q.reshape(n, C, 9 * NB)], 2)
    return torch.cat([at[:, None], ch.reshape(n, -1)], 1)


def _unpack(X: Tensor, channels: List[int]) -> Tuple[Tensor, Tensor, Tensor]:
    n = X.shape[0]
    ss, vs, Qs = [], [], []
    for c in channels:
        blk = X[:, 1 + c * CH_W:1 + (c + 1) * CH_W]
        ss.append(blk[:, :NB]); vs.append(blk[:, NB:4 * NB].reshape(n, NB, 3)); Qs.append(blk[:, 4 * NB:].reshape(n, NB, 3, 3))
    return torch.cat(ss, 1), torch.cat(vs, 1), torch.cat(Qs, 1)          # bands of all channels side by side


def invariants(s: Tensor, v: Tensor, Q: Tensor) -> Tensor:
    """6 per band (nbody_moments.self_invariants for any number of bands): s, |v|^2, trQ^2, trQ^3, v'Qv, |Qv|^2."""
    trQ2 = (Q * Q).sum((-1, -2))
    trQ3 = torch.einsum('paij,pajk,paki->pa', Q, Q, Q)
    Qv = torch.einsum('paij,paj->pai', Q, v)
    return torch.stack([s, (v * v).sum(-1), trQ2, trQ3, (v * Qv).sum(-1), (Qv * Qv).sum(-1)], 1).reshape(s.shape[0], -1)


def bases(v: Tensor, Q: Tensor) -> Tuple[Tensor, Tensor]:
    """tt (n, 1 + 4 nb, 3, 3): I and per band {Q, v v', Q^2, S(Q v v')}; tr (n, 3 nb, 3, 3): per band
    {E(v), E(Q v), S(Q E(v))} (nbody_moments.self_bases for any number of bands)."""
    n, nbd = v.shape[0], v.shape[1]
    I3 = torch.eye(3, device=v.device, dtype=v.dtype).expand(n, 3, 3)
    vv = v[..., :, None] * v[..., None, :]
    Ev = nbm.skew(v)
    per_tt = torch.stack([Q, vv, torch.matmul(Q, Q), nbm.sym(torch.matmul(Q, vv))], 2)
    tt = torch.cat([I3[:, None], per_tt.reshape(n, 4 * nbd, 3, 3)], 1)
    per_tr = torch.stack([Ev, nbm.skew(torch.einsum('paij,paj->pai', Q, v)), nbm.sym(torch.matmul(Q, Ev))], 2)
    return tt, per_tr.reshape(n, 3 * nbd, 3, 3)


class PolySelf(nn.Module):
    def __init__(self, channels=("sat1", "sat3"), hidden=(128, 64, 128, 64), cut: float = CUT):
        super().__init__()
        self.channels = [nb.CHANNELS.index(c) for c in channels]
        self.cut = float(cut)
        nbd = NB * len(self.channels)
        self.n_in = 6 * nbd
        self.n_tt, self.n_tr = 1 + 4 * nbd, 3 * nbd
        self.n_coef = 2 * self.n_tt + self.n_tr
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

    @torch.no_grad()
    def fit_normalisation(self, X: Tensor):
        s, v, Q = _unpack(X, self.channels)
        inp = invariants(s, v, Q)
        self.in_mean.copy_(inp.mean(0)); self.in_std.copy_(inp.std(0).clamp_min(1e-6))
        tt, tr = bases(v, Q)
        nt, nr = tt.pow(2).sum((-1, -2)).mean(0), tr.pow(2).sum((-1, -2)).mean(0)
        self.basis_scale.copy_(torch.cat([nt, nt, nr]).sqrt().clamp_min(1e-6))

    def forward(self, X: Tensor) -> Tensor:
        """Dimensionless symmetric block B_tt (n, 6, 6)."""
        s, v, Q = _unpack(X, self.channels)
        c = self.net((invariants(s, v, Q) - self.in_mean) / self.in_std) / self.basis_scale
        tt, tr = bases(v, Q)
        n1 = self.n_tt
        TT = torch.einsum('pb,pbij->pij', c[:, :n1], tt)
        RR = torch.einsum('pb,pbij->pij', c[:, n1:2 * n1], tt)
        TR = torch.einsum('pb,pbij->pij', c[:, 2 * n1:], tr)
        return torch.cat([torch.cat([TT, TR], 2), torch.cat([TR.transpose(1, 2), RR], 2)], 1)
