"""The current stack's two-body net, TwoBodyMLP (data/models/two_body_mlp32_exact.*): a drop-in for TwoBodyCombined.

CPU only. The GPU pair kernel that evaluates the same trunk (NNMobTorch, two_body_backend "mlp") checks itself
against the torch model when the operator is built.
"""
import numpy as np
import pytest
import torch

from src.model_archs import TwoBodyCombined, TwoBodyMLP, load_two_body_state

PT = "data/models/two_body_mlp32_exact.pt"
WT = "data/models/two_body_mlp32_exact.wt"
# exact two-sphere coefficients (cross c0..c4, self c5..c9; network convention) from the twin-multipole series
EXACT = {
    2.05: [3.884597181e-02, 2.306257644e-02, 9.801137678e-03, 4.878571564e-03, -4.541654814e-04,
           -1.003209041e-02, -1.853866603e-03, -2.758089645e-03, -7.809396488e-04, -6.740439541e-03],
    2.2: [3.466692332e-02, 2.073493681e-02, 8.315683555e-03, 3.803904903e-03, -1.203218079e-03,
          -6.915444749e-03, -8.773855936e-04, -1.170045316e-03, -3.658251968e-04, -2.950455493e-03],
    3.0: [2.497460269e-02, 1.424783311e-02, 4.423257699e-03, 1.474218614e-03, -7.097780795e-04,
          -2.054173569e-03, -9.354374080e-05, -8.455429543e-05, -2.314655234e-05, -2.827573279e-04],
    5.0: [1.550351167e-02, 8.169959688e-03, 1.591560686e-03, 3.183103680e-04, -1.589378833e-04,
          -2.986848456e-04, -3.804491688e-06, -1.867761617e-06, -3.317577095e-07, -1.062588144e-05],
    7.5: [1.048531619e-02, 5.368040858e-03, 7.073554872e-04, 9.431404255e-05, -4.715176131e-05,
          -6.118899403e-05, -3.237664274e-07, -1.021210298e-07, -1.235999710e-08, -8.784396878e-07],
}


def features(d: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    r2 = (d - 5.01) ** 2
    return torch.cat([d[:, None] * u, d[:, None], r2[:, None], (r2 * r2)[:, None], (d - 2.0)[:, None]], 1)


def blocks(c: np.ndarray, d_vec: torch.Tensor, is_self: bool) -> torch.Tensor:
    return TwoBodyCombined(4).make_mobility(torch.as_tensor(c, dtype=torch.float32), d_vec, is_self)


def test_load_two_body_state_picks_the_class():
    assert isinstance(load_two_body_state(torch.load(WT, weights_only=True)), TwoBodyMLP)
    assert type(load_two_body_state(TwoBodyCombined(4).state_dict())) is TwoBodyCombined


def test_torchscript_matches_state_dict_and_coefficients():
    pt = torch.jit.load(PT).eval()
    wt = load_two_body_state(torch.load(WT, weights_only=True)).eval()
    g = torch.Generator().manual_seed(0)
    d = torch.linspace(2.02, 8.5, 500)
    u = torch.randn(500, 3, generator=g)
    u = u / u.norm(dim=1, keepdim=True)
    X = features(d, u)
    with torch.no_grad():
        for a, b in zip(pt.predict_mobility(X), wt.predict_mobility(X)):
            assert torch.equal(a, b)
        c = wt.coefficients(X[:, 3:])
        K_s, K_t = wt.predict_mobility(X)
        d_vec = -X[:, :3] / X[:, 3:4]   # predict_mobility's unit vector (fp32)
        assert torch.allclose(K_t, blocks(c[:, :5].numpy(), d_vec, False), atol=1e-9, rtol=1e-6)
        assert torch.allclose(K_s, blocks(c[:, 5:].numpy(), d_vec, True), atol=1e-9, rtol=1e-6)
        F_s, F_t = torch.randn(500, 6, generator=g), torch.randn(500, 6, generator=g)
        v = wt.predict_velocity(X, F_s, F_t, torch.tensor(1.0))
        assert torch.allclose(v, (K_s @ F_s[..., None] + K_t @ F_t[..., None])[..., 0], atol=1e-7)


@pytest.mark.parametrize("dist", sorted(EXACT))
def test_close_to_exact_two_sphere_functions(dist):
    """Cross block within 0.1 % and self block within 0.1 % of |M0| of the exact functions (the fit is
    <= 0.09 % / 0.18 % over gaps >= 0.02)."""
    wt = load_two_body_state(torch.load(WT, weights_only=True)).eval()
    u = torch.tensor([[0.48, -0.6, 0.64]])
    X = features(torch.tensor([dist]), u)
    with torch.no_grad():
        K_s, K_t = wt.predict_mobility(X)
    ex = np.asarray(EXACT[dist])[None]
    Kt_ex, Ks_ex = blocks(ex[:, :5], -u, False), blocks(ex[:, 5:], -u, True)
    m0 = np.sqrt(3 / (6 * np.pi) ** 2 + 3 / (8 * np.pi) ** 2)
    assert (K_t - Kt_ex).norm() / Kt_ex.norm() < 1e-3
    assert (K_s - Ks_ex).norm() / m0 < 1e-3


def test_cpu_operator_loads_pt_and_wt():
    from src.mob_op_2b_combined import NNMob
    rng = np.random.default_rng(3)
    pos = np.array([[0.0, 0.0, 0.0], [2.3, 0.4, -0.2], [0.5, 2.6, 1.0], [5.0, -1.0, 3.0]])
    config = np.concatenate([pos, np.tile([0.0, 0.0, 0.0, 1.0], (4, 1))], axis=1)
    force = rng.standard_normal((4, 6))
    a = NNMob("sphere", "data/models/self_interaction_model.pt", PT, nn_only=False, rpy_only=False,
              switch_dist=8.0).apply(config, force, 1.0)
    b = NNMob("sphere", "data/models/self_interaction_model.pt", WT, nn_only=False, rpy_only=False,
              switch_dist=8.0).apply(config, force, 1.0)
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-7)   # TorchScript vs eager fp32
