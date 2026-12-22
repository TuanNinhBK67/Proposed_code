"""Tests for fas_sim.physics.spherical_j0 (manuscript Eq. (2) and R_l)."""
import numpy as np
import pytest

from fas_sim.physics import spherical_j0


# ---- normal values ----------------------------------------------------------

@pytest.mark.parametrize("x, expected", [
    (np.pi / 2, 2 / np.pi),   # ports lambda/4 apart
    (np.pi, 0.0),             # ports lambda/2 apart -> uncorrelated
    (2 * np.pi, 0.0),         # ports lambda apart
])
def test_hand_computed_values(x, expected):
    np.testing.assert_allclose(spherical_j0(x), expected, rtol=0, atol=1e-15)


def test_matches_sin_over_x_reference():
    x = np.linspace(0.1, 50.0, 1000)
    np.testing.assert_allclose(spherical_j0(x), np.sin(x) / x, rtol=1e-12, atol=1e-14)


# ---- boundary ---------------------------------------------------------------

def test_value_at_zero_is_exactly_one():
    assert spherical_j0(0.0) == 1.0
    assert spherical_j0(0) == 1.0


@pytest.mark.parametrize("x", [1e-4, 1e-6, 1e-8])
def test_small_argument_matches_taylor_series(x):
    np.testing.assert_allclose(spherical_j0(x), 1 - x**2 / 6 + x**4 / 120, rtol=1e-15, atol=0)


# ---- invariants -------------------------------------------------------------

def test_is_even_and_keeps_shape_and_dtype():
    x = np.linspace(-10.0, 10.0, 12).reshape(3, 4)
    out = spherical_j0(x)
    assert out.shape == (3, 4)
    assert out.dtype == np.float64
    np.testing.assert_allclose(out, spherical_j0(-x), rtol=1e-15, atol=0)


def test_accepts_scalar_list_and_integer_input():
    assert np.shape(spherical_j0(1.5)) == ()
    np.testing.assert_allclose(spherical_j0([0, 1, 2]), [1.0, np.sin(1.0), np.sin(2.0) / 2], rtol=1e-15)
    assert spherical_j0(np.arange(3)).dtype == np.float64


def test_is_spherical_not_cylindrical_bessel():
    x0 = 2.404825557695773              # first zero of the cylindrical J0
    np.testing.assert_allclose(spherical_j0(x0), 0.2794, atol=1e-4)  # sin(x0)/x0, far from 0


def test_correlation_bounded_by_one():
    x = np.linspace(-100.0, 100.0, 2001)
    assert np.all(np.abs(spherical_j0(x)) <= 1.0)


# ---- invalid input ----------------------------------------------------------

@pytest.mark.parametrize("bad", [1 + 1j, np.array([0.0, 1j]), np.nan, np.inf, -np.inf,
                                 np.array([1.0, np.nan]), "abc"])
def test_rejects_invalid_input(bad):
    with pytest.raises(ValueError):
        spherical_j0(bad)