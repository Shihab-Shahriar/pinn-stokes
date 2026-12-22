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

PI = np.pi


@pytest.fixture(autouse=True)
def _default_dtype():
    """float64 by default in this file's tests only: the default is global to the pytest session."""
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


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


def _mixture(P=18, lam=3.0, seed=3):
    rng = np.random.default_rng(seed)
    a = sample_radii(P, lam, "cont", rng)
    return torch.as_tensor(gen_box(a, 0.15, rng)), torch.as_tensor(a)


def test_self_features_reduce_to_monodisperse_and_block_is_symmetric_and_equivariant():
    from scipy.spatial.transform import Rotation
    from src import nbody_moments as nbm
    from src.poly import diag as dg
    rng = np.random.default_rng(1)
    P = 20
    pos, a = torch.as_tensor(gen_box(np.ones(P), 0.15, rng)), torch.ones(P)
    t = torch.arange(P)
    X = dg.self_rows(pos, a, t)
    rel = pos[None] - pos[:, None]
    mask = ((rel.norm(dim=-1) <= 8) & ~torch.eye(P, dtype=torch.bool)).double()
    Xm = nbm.self_moment_features(rel, mask)
    for c in range(3):                                      # every channel is the equal-sphere row when a = 1
        assert float((X[:, 1 + c * 104:1 + (c + 1) * 104] - Xm).abs().max()) < 1e-12
    pos, a = _mixture()
    t = torch.arange(len(a))
    m = dg.PolySelf()
    torch.nn.init.normal_(m.net[-1].weight, std=0.3)
    B = m(dg.self_rows(pos, a, t))
    assert float((B - B.transpose(1, 2)).abs().max()) < 1e-12
    Rm = torch.as_tensor(Rotation.random(random_state=2).as_matrix())
    R6 = torch.block_diag(Rm, Rm)
    assert float((m(dg.self_rows(pos @ Rm.T, a, t)) - R6 @ B @ R6.T).abs().max()) < 1e-10
    # a uniform scaling of the configuration leaves the dimensionless block unchanged
    assert float((m(dg.self_rows(2.5 * pos, 2.5 * a, t)) - B).abs().max()) < 1e-10


def test_sampled_columns_give_the_full_matrix_residuals():
    from experiments.poly.nbody_poly import sampled_residual
    from src.poly.models import TwoBodyPoly
    pos, a = _mixture(P=16, lam=4.0, seed=5)
    P = len(a)
    tb = TwoBodyPoly(16, 2).double()
    g = torch.Generator().manual_seed(0)
    M = torch.randn(6 * P, 6 * P, generator=g, dtype=torch.float64)
    M = M + M.T                                             # any reciprocal matrix
    _, ni, nj, Kc = nb.two_body_matrix(pos, a, tb)
    M4 = M.reshape(P, 6, P, 6)
    full = M4[ni, :, nj, :] - Kc
    src = np.array([2, 7, 11])
    cols = (6 * src[:, None] + np.arange(6)).reshape(-1)
    si, sj, R = sampled_residual(M[:, cols].numpy(), src, ni, nj, Kc, P)
    key = {(int(i), int(j)): k for k, (i, j) in enumerate(zip(ni, nj))}
    assert len(si) == sum(1 for i, j in key if i in src or j in src) > 0
    idx = torch.tensor([key[(int(i), int(j))] for i, j in zip(si, sj)])
    assert float((R - full[idx]).abs().max()) < 1e-12


def test_operator_matrix_is_symmetric_and_apply_matches_it(tmp_path):
    import json
    from src.poly import diag as dg
    from src.poly.models import TwoBodyPoly
    from src.poly.operator import PolyMob
    torch.manual_seed(0)
    runs = {}
    for name, m, meta in (("2b", TwoBodyPoly(16, 2), dict(hidden=16, depth=2)),
                          ("nb", nb.PolyMoments(), dict(channels=["sat1", "sat3"], use_beta=True, two_body="2b")),
                          ("diag", dg.PolySelf(), dict(channels=["sat1", "sat3"], hidden=[128, 64, 128, 64], two_body="2b"))):
        if name != "2b":
            torch.nn.init.normal_(m.net[-1].weight, std=0.05)
        d = tmp_path / name
        d.mkdir()
        torch.save(m.state_dict(), d / "model.wt")
        (d / "model.json").write_text(json.dumps(meta))
        runs[name] = d
    op = PolyMob(runs["2b"], pair=runs["nb"], diag=runs["diag"], device="cpu", work=200.0)     # several chunks
    pos, a = _mixture(P=20, lam=4.0, seed=7)
    Ms = {t: op.matrix(pos, a, t) for t in ("rpy", "2b", "pair", "all")}
    for t, M in Ms.items():
        assert float((M - M.T).abs().max()) < 1e-12, t
    assert float((Ms["pair"] - Ms["2b"]).abs().max()) > 0 and float((Ms["all"] - Ms["pair"]).abs().max()) > 0
    P = len(a)
    off = ~torch.eye(P, dtype=torch.bool)
    assert float((Ms["all"] - Ms["pair"]).reshape(P, 6, P, 6).permute(0, 2, 1, 3)[off].abs().max()) == 0     # diagonal blocks only
    F = torch.randn(P, 6, dtype=torch.float64)
    U = op.apply(pos, a, F, viscosity=2.0)
    assert np.abs(U - (Ms["all"] @ F.reshape(-1)).reshape(P, 6).numpy() / 2.0).max() < 1e-12
    # isolated spheres: Stokes (without the diagonal model, whose random weights here give a constant block)
    far = torch.tensor([[0.0, 0, 0], [1e7, 0, 0]], dtype=torch.float64)
    M = op.matrix(far, torch.tensor([1.0, 3.0], dtype=torch.float64), "pair")
    assert abs(float(M[0, 0]) * 6 * PI - 1) < 1e-6 and abs(float(M[9, 9]) * 8 * PI * 27 - 1) < 1e-6
    # a model trained on another two-body net is refused
    (runs["nb"] / "model.json").write_text(json.dumps(dict(channels=["sat1", "sat3"], use_beta=True, two_body="other")))
    with pytest.raises(AssertionError):
        PolyMob(runs["2b"], pair=runs["nb"], device="cpu")


def test_source_and_forcing_helpers():
    from src.poly.dataset import column_forces, pick_sources, random_forcings
    rng = np.random.default_rng(0)
    a = sample_radii(40, 8.0, "bi", rng)
    src = pick_sources(a, 5, rng)
    assert len(np.unique(src)) == 5 and 2 <= int((a[src] == 8).sum()) <= 3
    F = column_forces(40, src)
    assert F.shape == (40, 6, 30) and F.sum() == 30 and F[src[1], 4, 10] == 1
    Fr = random_forcings(a, rng)
    assert np.allclose(np.linalg.norm(Fr[:, :3, 1], axis=1), 1) and np.allclose(np.linalg.norm(Fr[:, 3:, 1], axis=1), 1)
    assert np.allclose(Fr[:, :3, 0], Fr[:, :3, 1] * np.sqrt(a)[:, None]) and np.allclose(Fr[:, 3:, 0], Fr[:, 3:, 1] * (a**1.5)[:, None])
