"""src/exact_two_sphere.py, the labels of the current stack's two-body MLP: against Wilson's tabulated mobility
functions, and internal consistency (series vs bispherical sums, the two-body nets' coefficient convention)."""
import numpy as np
import pytest

from src import exact_two_sphere as ex

# Wilson's lambda = 1 mobility functions (Stokesian Dynamics' find_resistance_scalars/
# scalars_general_mobility_midfield.txt, columns xa ya yb xc yc); "11" = self (gamma 0), "12" = cross (gamma 1).
# Over the whole lambda = 1 table (27 distances, 2.025..4.5) the exact functions agree to 1.6e-7.
WILSON = {
    2.05: {"11": [8.10899612e-01, 9.65055444e-01, 3.46591516e-02, 9.80372852e-01, 8.30594326e-01],
           "12": [7.32229252e-01, 4.34719331e-01, -1.23164751e-01, 1.22611874e-01, -1.14144684e-02]},
    2.5: {"11": [9.23383272e-01, 9.93896272e-01, 4.62088768e-03, 9.97168218e-01, 9.74187210e-01],
          "12": [5.62687387e-01, 3.32483820e-01, -8.02231641e-02, 6.42126702e-02, -2.78382986e-02]},
    4.0: {"11": [9.86769359e-01, 9.99716298e-01, 1.20213740e-04, 9.99947843e-01, 9.98914403e-01],
          "12": [3.60470571e-01, 1.95313979e-01, -3.12513965e-02, 1.56252497e-02, -7.76882817e-03]},
}


@pytest.mark.parametrize("s", sorted(WILSON))
def test_matches_wilson_table(s):
    f = ex.mobility_functions([s])
    for tag, ref in WILSON[s].items():
        got = [f[k + tag][0] for k in ("xa", "ya", "yb", "xc", "yc")]
        np.testing.assert_allclose(got, ref, rtol=0, atol=5e-7)


@pytest.mark.parametrize("s", [2.01, 2.1, 3.0, 6.0])
def test_series_xa_matches_bispherical(s):
    """The X^A twin-multipole series (with its singular part summed in closed form) vs the closed-form bispherical sums."""
    R = ex.resistance_series([s])
    B = ex.bispherical([s])
    np.testing.assert_allclose(R["XA11"][0], 0.5 * (B["co"][0] + B["sq"][0]), rtol=1e-6)
    np.testing.assert_allclose(R["XA12"][0], 0.5 * (B["co"][0] - B["sq"][0]), rtol=1e-6, atol=1e-9)


def test_far_field_tends_to_isolated_and_rpy():
    f = ex.mobility_functions([40.0])
    for k in ("xa11", "ya11", "xc11", "yc11"):
        assert abs(f[k][0] - 1.0) < 1e-5
    # RPY cross terms at s = 40 (unit radii): x^a_12 = 3/(2s) - 1/s^3, y^a_12 = 3/(4s) + 1/(2s^3)
    s = 40.0
    np.testing.assert_allclose(f["xa12"][0], 1.5 / s - 1 / s**3, rtol=1e-4)
    np.testing.assert_allclose(f["ya12"][0], 0.75 / s + 0.5 / s**3, rtol=1e-4)


def test_network_coefficient_convention():
    """to_network_coefficients is the convention the two-body nets predict (cross c0..c4, self c5..c9)."""
    c = ex.network_coefficients([3.0, 7.5])
    f = ex.mobility_functions([3.0, 7.5])
    np.testing.assert_allclose(c[:, 0], f["xa12"] / (6 * np.pi))
    np.testing.assert_allclose(c[:, 2], -f["yb12"] / (4 * np.pi))
    np.testing.assert_allclose(c[:, 5], (f["xa11"] - 1) / (6 * np.pi))
    np.testing.assert_allclose(c[:, 9], (f["yc11"] - 1) / (8 * np.pi))
    # the regression values tests/test_two_body_mlp.py checks the published net against
    np.testing.assert_allclose(c[0, :3], [2.497460269e-02, 1.424783311e-02, 4.423257699e-03], rtol=1e-8)


def test_stored_coefficients_are_the_K300_series():
    coef = ex.load_series_coeffs()
    assert set(coef) == {"xa", "ya", "yb", "yc"} and all(len(v) == ex.K + 1 for v in coef.values())
