"""NeMO mobility operator for spheres of unequal radii (dense, O(N^2); meant for N up to ~1000).

    op = PolyMob("experiments/runs_poly/2b_L10_h32x2", pair="experiments/runs_poly/nb_<name>",
                 diag="experiments/runs_poly/diag_<name>")
    U = op.apply(positions, radii, forces, viscosity)      # (N, 6) [U; Omega] for (N, 6) [F; T]
    M = op.matrix(positions, radii)                        # (6N, 6N) torch tensor, mu = 1

Terms (src/poly/models.py, src/poly/nbody.py, src/poly/diag.py), lengths in any unit, radii a_i:
  self      isolated spheres, 1 / (6 pi a), 1 / (8 pi a^3)
  two-body  the size-aware two-body net for pairs with centre distance <= pair_cut mean radii (cross blocks and
            both spheres' self blocks); unequal-sphere RPY for every other pair
  pair      the moments many-body correction to the cross blocks of the same near pairs
  diag      the many-body correction to every sphere's own block
`terms` selects how far the hierarchy goes: "rpy" (RPY for every pair), "2b", "pair" (two-body + pair
correction) or "all".  The three learned models go together: the pair and diagonal models are trained on the
residual of this two-body net (their model.json names it).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch import Tensor

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.poly import nbody as nb  # noqa: E402
from src.poly.models import TwoBodyPoly  # noqa: E402

TERMS = ("rpy", "2b", "pair", "all")


def load_two_body(run, dtype=torch.float64, device="cuda") -> TwoBodyPoly:
    run = Path(run)
    meta = json.loads((run / "model.json").read_text())
    m = TwoBodyPoly(meta["hidden"], meta["depth"])
    m.load_state_dict(torch.load(run / "model.wt", map_location="cpu"))
    return m.to(device=device, dtype=dtype).eval()


def load_pair_model(run, dtype=torch.float64, device="cuda") -> nb.PolyMoments:
    run = Path(run)
    meta = json.loads((run / "model.json").read_text())
    m = nb.PolyMoments(channels=meta["channels"], use_beta=meta["use_beta"], hidden=tuple(meta.get("hidden", (128, 64, 128, 64))))
    m.load_state_dict(torch.load(run / "model.wt", map_location="cpu"))
    return m.to(device=device, dtype=dtype).eval()


def load_diag_model(run, dtype=torch.float64, device="cuda"):
    from src.poly import diag as dg
    run = Path(run)
    meta = json.loads((run / "model.json").read_text())
    m = dg.PolySelf(channels=meta["channels"], hidden=tuple(meta["hidden"]))
    m.load_state_dict(torch.load(run / "model.wt", map_location="cpu"))
    return m.to(device=device, dtype=dtype).eval()


class PolyMob:
    def __init__(self, two_body, pair=None, diag=None, pair_cut: float = nb.PAIR_CUT, nbr_cut: float = nb.NBR_CUT,
                 device: Optional[str] = None, dtype=torch.float64, work: float = 2.0e5):
        """two_body / pair / diag: run directories (model.wt + model.json).  work: pair rows are built in chunks
        of about work / N pairs (their temporaries are n_pairs x N)."""
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype
        self.two_body = load_two_body(two_body, dtype, self.device)
        self.pair = None if pair is None else load_pair_model(pair, dtype, self.device)
        self.diag = None if diag is None else load_diag_model(diag, dtype, self.device)
        for name, run in (("pair", pair), ("diag", diag)):
            if run is not None:
                base = json.loads((Path(run) / "model.json").read_text()).get("two_body")
                assert base is None or Path(base).name == Path(two_body).name, \
                    f"the {name} model was trained on the residual of {base}, not of {two_body}"
        self.pair_cut, self.nbr_cut, self.work = float(pair_cut), float(nbr_cut), float(work)

    def _t(self, x) -> Tensor:
        return torch.as_tensor(np.asarray(x) if not torch.is_tensor(x) else x, dtype=self.dtype, device=self.device)

    @torch.no_grad()
    def matrix(self, positions, radii, terms: str = "all") -> Tensor:
        """Grand mobility matrix (6N, 6N) for mu = 1: rows 6 t + i (U then Omega), columns 6 s + j (F then T)."""
        assert terms in TERMS, terms
        pos, a = self._t(positions), self._t(radii).reshape(-1)
        P = pos.shape[0]
        assert pos.shape == (P, 3) and a.shape == (P,)
        if terms == "rpy":
            return nb.two_body_matrix(pos, a, None)[0]
        M, ni, nj, _ = nb.two_body_matrix(pos, a, self.two_body, pair_cut=self.pair_cut)
        if terms == "2b":
            return M
        M4 = M.reshape(P, 6, P, 6)
        if self.pair is not None and len(ni):
            step = max(16, int(self.work / P))
            for c in range(0, len(ni), step):
                i, j = ni[c:c + step], nj[c:c + step]
                X = nb.pair_rows(pos, a, i, j, nbr_cut=self.nbr_cut)
                D = self.pair(X) * nb.block_scale(X[:, 5])
                M4[i, :, j, :] += D
                M4[j, :, i, :] += D.transpose(1, 2)
        if terms == "all" and self.diag is not None:
            from src.poly import diag as dg
            ar = torch.arange(P, device=self.device)
            step = max(16, int(self.work / P))
            for c in range(0, P, step):
                t = ar[c:c + step]
                X = dg.self_rows(pos, a, t, cut=self.diag.cut)
                M4[t, :, t, :] += self.diag(X) * nb.block_scale(a[t])
        return M

    @torch.no_grad()
    def apply(self, positions, radii, forces, viscosity: float = 1.0, terms: str = "all") -> np.ndarray:
        """Velocities (N, 6) [U; Omega] for forces (N, 6) [F; T]; (N, 6, R) in, (N, 6, R) out for R loadings."""
        M = self.matrix(positions, radii, terms)
        F = self._t(forces)
        P = M.shape[0] // 6
        V = (M @ F.reshape(6 * P, -1)).reshape(F.shape) / viscosity
        return V.cpu().numpy()
