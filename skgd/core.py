"""The formulas of the paper, in one place.

Notation (as in the paper)
--------------------------
Psi        objective function            xi, zeta   points of R^n
vartheta   convex parameter in [0, 1]    varkappa   weight function
varsigma   modulus (strong part)         Lambda     smoothness constant
Theta      lim_{t->0+} varkappa(t)/t     Upsilon    varkappa'(1)
omega      parameter of the weight family  varkappa_omega(t) = t + omega t (1 - t)   (eq. 2.2)
nu         order of the Riemann-Liouville integral
"""
import numpy as np
from scipy.integrate import quad

OMEGAS = (0.0, 0.25, 0.5)          # the values of omega used in all experiments


# ----------------------------------------------------------------- weight family (Section 2)
def kappa(t, omega):
    """Weight family (2.2): varkappa_omega(t) = t + omega t (1 - t)."""
    return t + omega * t * (1 - t)


def Theta(omega):
    """Theta = lim_{t->0+} varkappa_omega(t)/t = 1 + omega."""
    return 1 + omega


def Upsilon(omega):
    """Upsilon = varkappa_omega'(1) = 1 - omega."""
    return 1 - omega


def K_nu(omega, nu):
    """Weight constant of Section 3.3 for the family (2.2): 1 + 2 omega nu / ((nu+1)(nu+2))."""
    return 1 + 2 * omega * nu / ((nu + 1) * (nu + 2))


# ----------------------------------------------------------------- strong varkappa-convexity
def definition_gap(Psi, x, y, t, omega, vs):
    """Right side minus left side of Definition 2.1 (>= 0 when the definition holds)."""
    d2 = np.sum((np.asarray(x) - np.asarray(y)) ** 2)
    return (kappa(t, omega) * Psi(x) + kappa(1 - t, omega) * Psi(y)
            - vs * t * (1 - t) * d2 - Psi(t * np.asarray(x) + (1 - t) * np.asarray(y)))


# ----------------------------------------------------------------- Section 3: rates and bounds
def rate(omega, vs, Lam):
    """Linear rate of Theorem 3.6: varrho = 1 - 2 varsigma Upsilon / Lambda."""
    return 1 - 2 * vs * Upsilon(omega) / Lam


def bias(omega, Psi_star):
    """Bias of Theorem 3.6: (Theta - Upsilon) Psi_star / Upsilon."""
    return (Theta(omega) - Upsilon(omega)) * Psi_star / Upsilon(omega)


def gd_bound(gap0, k, omega, vs, Lam, Psi_star):
    """Bound (3.5) of Theorem 3.6 on Psi(xi_k) - Psi_star (sharper form with (1 - varrho^k))."""
    r = rate(omega, vs, Lam)
    return r ** k * gap0 + (1 - r ** k) * bias(omega, Psi_star)


def pl_slack(grad_sq, Psi_val, omega, vs, Psi_star):
    """||grad||^2 - 4 varsigma (Upsilon Psi - Theta Psi_star); Theorem 3.4 says this is >= 0."""
    return grad_sq - 4 * vs * (Upsilon(omega) * Psi_val - Theta(omega) * Psi_star)


def aposteriori_bound(Psi_val, grad_sq, omega, vs):
    """A posteriori bound C(xi) of Corollary 3.13, eq. (3.10), on Psi(xi) - Psi_star.
    Needs only the loss value and the gradient, not Psi_star."""
    return ((Theta(omega) - Upsilon(omega)) * Psi_val + grad_sq / (4 * vs)) / Theta(omega)


# ----------------------------------------------------------------- Section 3.3: fractional HH
def fractional_mean(phi, nu):
    """M_nu = (nu/2) int_0^1 tau^(nu-1) [phi(tau) + phi(1 - tau)] dtau, for phi(t) = Psi(a + t(b - a)).
    The weight tau^(nu-1) is handled exactly by QUADPACK (weight='alg')."""
    val, _ = quad(lambda t: phi(t) + phi(1 - t), 0, 1, weight="alg", wvar=(nu - 1, 0),
                  limit=200, epsabs=1e-13, epsrel=1e-13)
    return nu / 2 * val


def hh_bounds(Psi, a, b, omega, vs, nu):
    """Left side, fractional mean, right side of Theorem 3.9 on the segment [a, b],
    and the right side without the strong term (varsigma = 0)."""
    a = np.asarray(a, float); b = np.asarray(b, float); d = b - a; d2 = d @ d
    h = kappa(0.5, omega)
    left = Psi((a + b) / 2) / (2 * h) + vs * d2 * (nu ** 2 - nu + 2) / (8 * h * (nu + 1) * (nu + 2))
    right0 = K_nu(omega, nu) * (Psi(a) + Psi(b)) / 2
    right = right0 - vs * nu * d2 / ((nu + 1) * (nu + 2))
    return left, fractional_mean(lambda t: Psi(a + t * d), nu), right, right0


# ----------------------------------------------------------------- the algorithm
def gradient_descent(grad, x0, Lam, K):
    """Iterates (3.4): xi_{k+1} = xi_k - grad Psi(xi_k) / Lambda, k = 0..K.  Returns an array (K+1, n)."""
    xs = [np.asarray(x0, float).copy()]
    for _ in range(K):
        xs.append(xs[-1] - grad(xs[-1]) / Lam)
    return np.array(xs)
