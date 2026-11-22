"""Two-body net for spheres of different radii.

An ordered pair (target t, source s) is described by two numbers,

    s    = r / abar,  abar = (a_t + a_s) / 2          (scaled centre distance, > 2)
    beta = (a_s - a_t) / (a_s + a_t)  in (-1, 1)       (size contrast; lambda = a_s / a_t = (1 + beta) / (1 - beta))

and by 11 scalar functions of them (e = unit vector from t to s, P = e e^T, Q = I - P, E_ab = eps_abc e_c):

    self block  K_s = M_tt - M0(a_t):   TT = (c0 P + c1 Q) / (6 pi a_t),  RT = c2 E / (4 pi a_t^2) = TR^T,
                                         RR = (c3 P + c4 Q) / (8 pi a_t^3)
    cross block K_t = M_ts:              TT = (c5 P + c6 Q) / (6 pi abar), RT = c7 E / (4 pi abar^2),
                                         TR = c8 E / (4 pi abar^2),       RR = (c9 P + c10 Q) / (8 pi abar^3)

(mu = 1; RT = angular velocity from force, TR = velocity from torque.)  The self block is in the target's own
units, so its coefficients are the relative change of the target's mobility; the cross block is in units of the
mean radius, in which the far field is the same function of s for every size ratio.

Equal spheres need 10 functions (c7 = c8); here the lower-left and upper-right corners of the cross block differ.
Reciprocity M_st = M_ts^T requires c5, c6, c9, c10 even in beta and c8(s, beta) = c7(s, -beta).  The trunk maps
(s, beta) -> 10 raw outputs [c0..c4, g5, g6, g9, g10, h]; the cross coefficients are built from the trunk at
+beta and -beta: c_k = (g_k(beta) + g_k(-beta)) / 2, c7 = h(beta), c8 = h(-beta).  So the pair matrix is
symmetric by construction, at two trunk evaluations per unordered pair.
"""
from __future__ import annotations

import math
from typing import Tuple

import torch
from torch import Tensor, nn

N_FEAT = 6


def pair_features(s: Tensor, beta: Tensor) -> Tensor:
    """[s, 1/s, log(s-2), beta, log(1-beta), log(1+beta)]: log(gap/a_t) and log(gap/a_s) are linear in these."""
    return torch.stack([s, 1.0 / s, torch.log(s - 2.0), beta, torch.log1p(-beta), torch.log1p(beta)], -1)


def skew(u: Tensor) -> Tensor:
    ux, uy, uz = u.unbind(-1)
    z = torch.zeros_like(ux)
    return torch.stack([torch.stack([z, uz, -uy], -1), torch.stack([-uz, z, ux], -1), torch.stack([uy, -ux, z], -1)], -2)


class TwoBodyPoly(nn.Module):
    def __init__(self, hidden: int = 64, depth: int = 3):
        super().__init__()
        layers = []
        last = N_FEAT
        for _ in range(depth):
            layers += [nn.Linear(last, hidden), nn.Tanh()]
            last = hidden
        layers.append(nn.Linear(last, 10))
        self.trunk = nn.Sequential(*layers)
        self.register_buffer("x_mean", torch.zeros(N_FEAT))
        self.register_buffer("x_std", torch.ones(N_FEAT))
        self.register_buffer("y_mean", torch.zeros(10))
        self.register_buffer("y_std", torch.ones(10))

    def raw(self, s: Tensor, beta: Tensor) -> Tensor:
        x = (pair_features(s, beta) - self.x_mean) / self.x_std
        return self.trunk(x) * self.y_std + self.y_mean

    def coefficients(self, s: Tensor, beta: Tensor) -> Tuple[Tensor, Tensor]:
        """(n, 11) coefficients of the ordered pair (t, s) and of the reversed pair (s, t)."""
        o1 = self.raw(s, beta)
        o2 = self.raw(s, -beta)
        ev = 0.5 * (o1[:, 5:9] + o2[:, 5:9])
        c_ts = torch.cat([o1[:, :5], ev[:, :2], o1[:, 9:10], o2[:, 9:10], ev[:, 2:]], 1)
        c_st = torch.cat([o2[:, :5], ev[:, :2], o2[:, 9:10], o1[:, 9:10], ev[:, 2:]], 1)
        return c_ts, c_st

    def blocks(self, e: Tensor, r: Tensor, a_t: Tensor, a_s: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """Dimensional 6x6 blocks (mu = 1) of the pair: K_self(t), M_ts, K_self(s), M_st.  e (n,3) unit t -> s."""
        abar = 0.5 * (a_t + a_s)
        c_ts, c_st = self.coefficients(r / abar, (a_s - a_t) / (a_s + a_t))
        Ks_t, Kc_ts = assemble_blocks(c_ts, e, a_t, abar)
        Ks_s, Kc_st = assemble_blocks(c_st, -e, a_s, abar)
        return Ks_t, Kc_ts, Ks_s, Kc_st


def _block(xa, ya, rt, tr, xc, yc, P, Q, E):
    TT = xa[:, None, None] * P + ya[:, None, None] * Q
    RR = xc[:, None, None] * P + yc[:, None, None] * Q
    RT = rt[:, None, None] * E
    TR = tr[:, None, None] * E
    return torch.cat([torch.cat([TT, TR], 2), torch.cat([RT, RR], 2)], 1)


def assemble_blocks(c: Tensor, e: Tensor, a_t: Tensor, abar: Tensor) -> Tuple[Tensor, Tensor]:
    """c (n, 11), e (n, 3) unit vector target -> source -> (K_self, K_cross), each (n, 6, 6)."""
    P = e[:, :, None] * e[:, None, :]
    Q = torch.eye(3, dtype=e.dtype, device=e.device) - P
    E = skew(e)
    pi = math.pi
    Ks = _block(c[:, 0] / (6 * pi * a_t), c[:, 1] / (6 * pi * a_t), c[:, 2] / (4 * pi * a_t**2),
                -c[:, 2] / (4 * pi * a_t**2), c[:, 3] / (8 * pi * a_t**3), c[:, 4] / (8 * pi * a_t**3), P, Q, E)
    Kc = _block(c[:, 5] / (6 * pi * abar), c[:, 6] / (6 * pi * abar), c[:, 7] / (4 * pi * abar**2),
                c[:, 8] / (4 * pi * abar**2), c[:, 9] / (8 * pi * abar**3), c[:, 10] / (8 * pi * abar**3), P, Q, E)
    return Ks, Kc


def self_mobility(a: Tensor) -> Tensor:
    """(n, 6, 6) isolated-sphere mobility, mu = 1."""
    d = torch.cat([(1.0 / (6 * math.pi * a))[:, None].expand(-1, 3), (1.0 / (8 * math.pi * a**3))[:, None].expand(-1, 3)], 1)
    return torch.diag_embed(d)


def rpy_cross(rvec: Tensor, a_t: Tensor, a_s: Tensor) -> Tensor:
    """Rotne-Prager-Yamakawa cross block M_ts (n, 6, 6) for non-overlapping spheres of different radii, mu = 1.
    rvec = x_t - x_s.  TT has the (a_t^2 + a_s^2) Faxen term; the rotational couplings are the point-torque ones."""
    r = rvec.norm(dim=-1)
    e = rvec / r[:, None]
    P = e[:, :, None] * e[:, None, :]
    I = torch.eye(3, dtype=rvec.dtype, device=rvec.device)
    r1, r3 = r[:, None, None], (r**3)[:, None, None]
    a2 = (a_t**2 + a_s**2)[:, None, None]
    TT = ((I + P) / r1 + a2 * (I - 3 * P) / (3 * r3)) / (8 * math.pi)
    # U_t = T_s x r / (8 pi r^3) with r = x_t - x_s  ->  TR_ab = eps_abc (-r_c)... written with skew(e): skew(e) w = w x e
    TR = skew(e) / (8 * math.pi * (r**2)[:, None, None])
    RR = (3 * P - I) / (16 * math.pi * r3)
    return torch.cat([torch.cat([TT, TR], 2), torch.cat([TR, RR], 2)], 1)
