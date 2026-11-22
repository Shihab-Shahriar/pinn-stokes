"""Unequal spheres (src/poly): exact two-sphere mobility, radius-following MFS, features, operator pieces."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.exact_two_sphere import mobility_functions  # noqa: E402
from src.poly import nbody as nb  # noqa: E402
from src.poly.dataset import gen_box, sample_radii  # noqa: E402
from src.poly.exact_two_sphere_poly import pair_mobility  # noqa: E402
from src.poly.models import rpy_cross  # noqa: E402

torch.set_default_dtype(torch.float64)
PI = np.pi


def test_exact_reduces_to_equal_spheres():
    for d in (2.1, 3.0, 6.0):
        f = mobility_functions(np.array([d]))
        M = pair_mobility(1.0, 1.0, d)[0]
        got = [M[2, 2] * 6 * PI, M[0, 0] * 6 * PI, M[5, 5] * 8 * PI, M[3, 3] * 8 * PI, M[2, 8] * 6 * PI, M[0, 6] * 6 * PI,
               M[5, 11] * 8 * PI, M[3, 9] * 8 * PI, M[3, 1] * 4 * PI, M[3, 7] * 4 * PI]
        ref = [f[k][0] for k in ("xa11", "ya11", "xc11", "yc11", "xa12", "ya12", "xc12", "yc12", "yb11", "yb12")]
        assert np.abs(np.array(got) - np.array(ref)).max() < 1e-10


@pytest.mark.parametrize("lam", [2.0, 4.0, 10.0])
def test_exact_symmetric_spd_and_rpy_far_field(lam):
    M = pair_mobility(1.0, lam, 1.0 + lam + 0.1)[0]
    assert np.abs(M - M.T).max() < 1e-12 and np.linalg.eigvalsh(M).min() > 0
    r = 30.0 * lam
    Mx = torch.as_tensor(pair_mobility(1.0, lam, r)[0])
    K = rpy_cross(torch.tensor([[0.0, 0.0, -r]]), torch.tensor([1.0]), torch.tensor([lam]))[0]
    assert float((K - Mx[:6, 6:]).abs().max() / Mx[:6, 6:].abs().max()) < 1e-6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("lam", [1.5, 2.0])
def test_het_mfs_matches_exact(lam):
    """Two independent methods: the series (formulas recalled from Jeffrey & Onishi) and the MFS."""
    from src.poly.mfs_het import HetMFS
    mfs = HetMFS(n0=234, a_max=2.0, backend="torch64")
    for gap, tol in ((2.0, 2e-6), (0.5, 1e-4), (0.1, 1e-2)):
        r = 1 + lam + gap
        M, _ = mfs.solve_mobility_matrix(np.array([[0, 0, 0], [0, 0, r]], float), radii=np.array([1.0, lam]))
        Mx = pair_mobility(1.0, lam, r)[0]
        d = np.concatenate([[1.0] * 3, [1.0] * 3, [lam**0.5] * 3, [lam**1.5] * 3])
        assert np.abs((M.cpu().numpy() - Mx) * d[:, None] * d[None, :]).max() * 6 * PI < tol


def test_pair_features_reduce_to_monodisperse_and_block_is_reciprocal():
    from src import nbody_moments as nbm
    rng = np.random.default_rng(0)
    P = 20
    a = torch.ones(P)
    pos = torch.as_tensor(gen_box(np.ones(P), 0.15, rng))
    i, j = nb.select_pairs(pos, a)
    X = nb.pair_rows(pos, a, i, j)
    idx = torch.arange(P)
    mid = 0.5 * (pos[i] + pos[j])
    mask = ((idx[None] != i[:, None]) & (idx[None] != j[:, None]) & ((pos[None] - mid[:, None]).norm(dim=-1) <= 8)).double()
    Xm = nbm.moment_features(pos[j] - pos[i], pos[None] - pos[i][:, None], mask, 5.01)
    for c in range(3):
        assert float((X[:, 6 + c * 104:6 + (c + 1) * 104] - Xm[:, 7:]).abs().max()) < 1e-12
    a = torch.as_tensor(sample_radii(P, 3.0, "cont", rng))
    pos = torch.as_tensor(gen_box(a.numpy(), 0.15, rng))
    i, j = nb.select_pairs(pos, a)
    m = nb.PolyMoments()
    torch.nn.init.normal_(m.net[-1].weight, std=0.3)
    B, Bs = m(nb.pair_rows(pos, a, i, j)), m(nb.pair_rows(pos, a, j, i))
    assert float((Bs - B.transpose(1, 2)).abs().max()) < 1e-12
    from scipy.spatial.transform import Rotation
    Rm = torch.as_tensor(Rotation.random(random_state=1).as_matrix())
    R6 = torch.block_diag(Rm, Rm)
    assert float((m(nb.pair_rows(pos @ Rm.T, a, i, j)) - R6 @ B @ R6.T).abs().max()) < 1e-10
