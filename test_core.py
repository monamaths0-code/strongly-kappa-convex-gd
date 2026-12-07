"""Fast unit tests of the formulas in skgd/core.py (run:  python -m pytest -q).

They check the closed forms used in the paper against direct numerical computation, on the
quadratic function of Example 5.1.  All tests together take a few seconds.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
from scipy.integrate import quad
from skgd import core

Q = np.array([[5.0, 2.0], [2.0, 2.0]])           # Example 5.1: varsigma = 0.5, Lambda = 6
XS = np.array([1.0, -1.0]); VS, LAM = 0.5, 6.0
RNG = np.random.default_rng(0)


def quad_fun(psi_star):
    return (lambda x: 0.5 * (x - XS) @ Q @ (x - XS) + psi_star), (lambda x: Q @ (x - XS))


@pytest.mark.parametrize("w", [0.0, 0.25, 0.5, 0.75])
def test_theta_upsilon_are_the_limits_of_assumption_2_4(w):
    h = 1e-7
    assert abs(core.kappa(h, w) / h - core.Theta(w)) < 1e-6
    assert abs((core.kappa(1, w) - core.kappa(1 - h, w)) / h - core.Upsilon(w)) < 1e-6
    assert core.kappa(1, w) == 1


@pytest.mark.parametrize("w", [0.25, 0.5])
@pytest.mark.parametrize("nu", [0.3, 1.0, 2.5])
def test_weight_constant_closed_form(w, nu):
    num, _ = quad(lambda t: core.kappa(t, w) + core.kappa(1 - t, w), 0, 1, weight="alg", wvar=(nu - 1, 0))
    assert abs(nu * num - core.K_nu(w, nu)) < 1e-10


def test_classical_case_omega_zero():
    """For omega = 0 the rate is the classical 1 - mu/Lambda (mu = 2 varsigma) and the bias is zero."""
    assert core.rate(0.0, VS, LAM) == pytest.approx(1 - 2 * VS / LAM)
    assert core.bias(0.0, 7.0) == 0.0


@pytest.mark.parametrize("psi_star", [0.0, 1.0])
@pytest.mark.parametrize("w", [0.0, 0.25, 0.5])
def test_definition_lemma_and_pl_bound_on_example_1(psi_star, w):
    P, G = quad_fun(psi_star)
    for _ in range(2000):
        x, y = RNG.normal(size=2) * 4, RNG.normal(size=2) * 4; t = RNG.uniform()
        assert core.definition_gap(P, x, y, t, w, VS) >= -1e-10                      # Definition 2.1
        lhs = core.Theta(w) * P(y)
        rhs = core.Upsilon(w) * P(x) + G(x) @ (y - x) + VS * np.sum((y - x) ** 2)
        assert lhs >= rhs - 1e-10                                                     # Lemma 3.1
        g = G(x); assert core.pl_slack(g @ g, P(x), w, VS, psi_star) >= -1e-10       # Theorem 3.4


@pytest.mark.parametrize("psi_star", [0.0, 1.0])
def test_gd_bound_and_aposteriori_bound(psi_star):
    P, G = quad_fun(psi_star)
    xs = core.gradient_descent(G, [4.0, 3.0], LAM, 40)
    gap = np.array([P(x) for x in xs]) - psi_star
    for w in core.OMEGAS:
        assert np.all(gap <= core.gd_bound(gap[0], np.arange(41), w, VS, LAM, psi_star) + 1e-12)   # Theorem 3.6
        for x, e in zip(xs, gap):
            g = G(x); assert core.aposteriori_bound(P(x), g @ g, w, VS) >= e - 1e-12              # Corollary 3.13


@pytest.mark.parametrize("w", [0.0, 0.25])
@pytest.mark.parametrize("nu", [0.5, 1.0, 3.0])
def test_fractional_hh_along_gradient_steps(w, nu):
    P, G = quad_fun(1.0)
    xs = core.gradient_descent(G, [4.0, 3.0], LAM, 6)
    for k in range(6):
        left, mean, right, right0 = core.hh_bounds(P, xs[k], xs[k + 1], w, VS, nu)          # Theorem 3.9
        assert left <= mean + 1e-11 <= right + 2e-11 and right <= right0


@pytest.mark.parametrize("nu", [0.5, 1.0, 2.0])
def test_hh_is_sharp_remark_3_10(nu):
    """Psi(xi) = xi^2 on [0, 1], omega = 0, varsigma = 1: both sides of (3.9) hold with equality."""
    left, mean, right, _ = core.hh_bounds(lambda x: float(x @ x), [0.0], [1.0], 0.0, 1.0, nu)
    assert left == pytest.approx(mean, abs=1e-12) and mean == pytest.approx(right, abs=1e-12)


def test_interval_arithmetic_encloses_the_true_value():
    from skgd import interval as iv
    a = (np.array([0.3]), np.array([0.7])); b = (np.array([1.1]), np.array([2.0]))
    lo, hi = iv.mul(iv.sub(a, b), iv.add(a, b))
    for x in np.linspace(0.3, 0.7, 11):
        for y in np.linspace(1.1, 2.0, 11):
            assert lo[0] <= (x - y) * (x + y) <= hi[0]
