"""Example 5.1 (quadratic function), Figures 1 and 2.

Psi(xi) = 1/2 (xi - xi_*)^T Q (xi - xi_*) + Psi_*,  Q = [[5, 2], [2, 2]],  varsigma = 0.5,  Lambda = 6.

Checks Definition 2.1, Lemma 3.1, Theorems 3.4, 3.6 and 3.9 on this function, the closed form of K_nu,
and the sharpness example of Remark 3.10(iv).

Output:  results/figures/figure1_example1_gd_bounds.pdf
         results/figures/figure2_example1_fractional_hh.pdf
         results/data/example1_theorem3.6.csv, example1_theorem3.9.csv
Time:    about 1 minute.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # makes "skgd" importable without installing
from skgd.paths import FIG, TAB, DATA
from skgd.plotting import apply_style, save_fig
import numpy as np, csv, os
from math import gamma
from scipy.integrate import quad
from scipy.optimize import minimize
import matplotlib.pyplot as plt

rng = np.random.default_rng(2026)

# ---------------- weight family ----------------
def kap(t, w):   return t + w*t*(1-t)
def Theta(w):    return 1 + w
def Upsilon(w):  return 1 - w
# numerical check of Theta, Upsilon
for w in [0, .25, .5, .75]:
    tt = 1e-7
    th = kap(tt, w)/tt; up = (kap(1, w)-kap(1-tt, w))/tt
    assert abs(th-Theta(w)) < 1e-6 and abs(up-Upsilon(w)) < 1e-6
print("Theta/Upsilon formulas: OK")

# ---------------- Example 1: quadratic ----------------
Q = np.array([[5., 2.], [2., 2.]])           # eigenvalues 1 and 6
ev = np.linalg.eigvalsh(Q); mu, Lam = ev[0], ev[-1]
vs = mu/2                                       # varsigma
xs = np.array([1., -1.])
def make_quad(Psi_star):
    P  = lambda x: 0.5*(x-xs)@Q@(x-xs) + Psi_star
    G  = lambda x: Q@(x-xs)
    return P, G
print(f"Example 1: eig(Q)={ev}, varsigma={vs}, Lambda={Lam}")

def check_def(P, w, vsig, n=200000, dim=2, scale=5):
    X = rng.normal(size=(n, dim))*scale; Y = rng.normal(size=(n, dim))*scale
    t = rng.uniform(size=n)
    lhs = np.array([P(t[i]*X[i]+(1-t[i])*Y[i]) for i in range(n)])
    rhs = np.array([kap(t[i], w)*P(X[i]) + kap(1-t[i], w)*P(Y[i])
                    - vsig*t[i]*(1-t[i])*np.sum((X[i]-Y[i])**2) for i in range(n)])
    return np.max(lhs-rhs)

def check_lemma(P, G, w, vsig, n=20000):
    worst = -np.inf
    for _ in range(n):
        x = rng.normal(size=2)*5; y = rng.normal(size=2)*5
        gap = Theta(w)*P(y) - (Upsilon(w)*P(x) + G(x)@(y-x) + vsig*np.sum((y-x)**2))
        worst = max(worst, -gap)
    return worst   # <= 0 means lemma holds

def check_thm1(P, G, w, vsig, Pstar, n=20000):
    worst = np.inf
    for _ in range(n):
        x = rng.normal(size=2)*5
        g2 = G(x)@G(x); rhs = 4*vsig*(Upsilon(w)*P(x) - Theta(w)*Pstar)
        worst = min(worst, g2 - rhs)
    return worst   # >= 0 means theorem holds

rows_checks = []
for Pstar in [1.0, 0.0]:
    P, G = make_quad(Pstar)
    for w in [0, .25, .5]:
        d = check_def(P, w, vs, n=40000)
        l = check_lemma(P, G, w, vs)
        t1 = check_thm1(P, G, w, vs, Pstar)
        rows_checks.append([Pstar, w, d, l, t1])
        print(f"Psi*={Pstar} omega={w}: def max(lhs-rhs)={d:.2e}  lemma worst={l:.2e}  Thm1 min slack={t1:.2e}")
        assert d <= 1e-9 and l <= 1e-9 and t1 >= -1e-9

# ---- Remark: (Theta-Upsilon)Psi >= 0 and 2 varsigma Upsilon <= Lambda
for w in [0, .25, .5]:
    assert 2*vs*Upsilon(w) <= Lam
print("2*varsigma*Upsilon <= Lambda : OK")

# ---------------- Theorem 3.6: GD ----------------
def run_gd(P, G, x0, Lam, K):
    x = x0.copy(); vals = [P(x)]; xs_ = [x.copy()]
    for _ in range(K):
        x = x - G(x)/Lam; vals.append(P(x)); xs_.append(x.copy())
    return np.array(vals), np.array(xs_)

def thm2_bound(e0, k, w, vsig, Lam, Pstar):
    rho = 1 - 2*vsig*Upsilon(w)/Lam
    bias = (Theta(w)-Upsilon(w))*Pstar/Upsilon(w)
    exact = rho**k*e0 + (1-rho**k)*bias      # sharper form
    stated = rho**k*e0 + bias                # user's form
    return exact, stated, rho

K = 40; x0 = np.array([4., 3.])
gd = {}
for Pstar in [1.0, 0.0]:
    P, G = make_quad(Pstar)
    vals, traj = run_gd(P, G, x0, Lam, K)
    gd[Pstar] = (vals, traj)
    e = vals - Pstar
    for w in [0, .25, .5]:
        ks = np.arange(K+1)
        ex, st, rho = thm2_bound(e[0], ks, w, vs, Lam, Pstar)
        assert np.all(e <= ex + 1e-12) and np.all(ex <= st + 1e-12)
    print(f"Theorem 3.6 holds for Psi*={Pstar}; e0={e[0]:.4f}")

with open(DATA / "example1_theorem3.6.csv", "w", newline="") as fh:
    wr = csv.writer(fh)
    wr.writerow(["k", "Psi*", "gap", "bound_w0", "bound_w0.25", "bound_w0.5", "rho_w0", "rho_w0.25", "rho_w0.5"])
    for Pstar in [1.0, 0.0]:
        e = gd[Pstar][0] - Pstar
        for k in [0, 1, 2, 5, 10, 20, 40]:
            bs = [thm2_bound(e[0], k, w, vs, Lam, Pstar) for w in [0, .25, .5]]
            wr.writerow([k, Pstar, f"{e[k]:.6e}"] + [f"{b[0]:.6e}" for b in bs] + [f"{b[2]:.6f}" for b in bs])

# ---------------- Theorem 3.9: RL fractional HH along GD step ----------------
def frac_mid(phi, nu):
    # Gamma(nu+1)/2 [J_{0+}^nu phi(1) + J_{1-}^nu phi(0)] = (nu/2) int tau^{nu-1}[phi(tau)+phi(1-tau)]
    f = lambda t: phi(t) + phi(1-t)
    val, _ = quad(f, 0, 1, weight='alg', wvar=(nu-1, 0), limit=200, epsabs=1e-13, epsrel=1e-13)
    return nu/2*val

def K_nu(w, nu):   # nu * int tau^{nu-1}[kap(tau)+kap(1-tau)]
    return 1 + 2*w*nu/((nu+1)*(nu+2))

def thm3(P, a, b, w, vsig, nu):
    d = b - a; d2 = d@d
    phi = lambda t: P(a + t*d)
    mid = frac_mid(phi, nu)
    h12 = kap(0.5, w)
    left = P((a+b)/2)/(2*h12) + vsig*d2*(nu**2-nu+2)/(8*h12*(nu+1)*(nu+2))
    right = K_nu(w, nu)*(P(a)+P(b))/2 - vsig*nu*d2/((nu+1)*(nu+2))
    right0 = K_nu(w, nu)*(P(a)+P(b))/2           # varsigma = 0 (plain kappa-convex)
    return left, mid, right, right0

# K_nu closed form check
for w in [.25, .5]:
    for nu in [.3, 1, 2.5]:
        num, _ = quad(lambda t: kap(t, w)+kap(1-t, w), 0, 1, weight='alg', wvar=(nu-1, 0))
        assert abs(nu*num - K_nu(w, nu)) < 1e-10
print("K_nu closed form: OK")

# sharpness: Psi = xi^2 on [0,1], kappa = identity, varsigma = 1, nu = 1  -> equality both sides
Psq = lambda x: float(x@x)
l, m, r, _ = thm3(Psq, np.array([0.]), np.array([1.]), 0.0, 1.0, 1.0)
print(f"Sharpness check (xi^2, nu=1): left={l:.12f} mid={m:.12f} right={r:.12f}")
for nu in [0.5, 2.0]:
    l, m, r, _ = thm3(Psq, np.array([0.]), np.array([1.]), 0.0, 1.0, nu)
    print(f"   nu={nu}: left={l:.12f} mid={m:.12f} right={r:.12f}")

rows3 = []
P, G = make_quad(1.0); traj = gd[1.0][1]
for k in [0, 1, 2, 5, 10]:
    for nu in [0.5, 1.0, 2.0]:
        for w in [0.0, 0.25]:
            l, m, r, r0 = thm3(P, traj[k], traj[k+1], w, vs, nu)
            assert l <= m + 1e-12 <= r + 2e-12
            rows3.append([k, nu, w, l, m, r, r0])
with open(DATA / "example1_theorem3.9.csv", "w", newline="") as fh:
    wr = csv.writer(fh); wr.writerow(["k", "nu", "omega", "left", "middle", "right", "right_varsigma0"])
    for r_ in rows3: wr.writerow([r_[0], r_[1], r_[2]] + [f"{v:.6f}" for v in r_[3:]])
print("Theorem 3.9 holds on all tested GD steps")

# ======================= FIGURES =======================
apply_style()
BLUE, VERM, GREEN, PURP, GREY = "#005AB4", "#D55E00", "#009E73", "#7A3E9D", "#8C8C8C"
COLS = {0: BLUE, .25: VERM, .5: GREEN}

# ---- Figure 1: Theorem 3.6 on Example 1, two panels
fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
for ax, Pstar, tag in zip(axs, [1.0, 0.0], ["(a)", "(b)"]):
    e = gd[Pstar][0] - Pstar; ks = np.arange(K+1)
    ax.semilogy(ks, e, color="black", marker="o", ms=4.5, lw=1.6, label=r"GD gap $\Psi(\xi_k)-\Psi_\star$")
    for w, ls in zip([0, .25, .5], ["-", "--", "-."]):
        ex, _, rho = thm2_bound(e[0], ks, w, vs, Lam, Pstar)
        ax.semilogy(ks, ex, color=COLS[w], ls=ls, label=rf"Theorem 3.6, $\omega={w}$  ($\varrho={rho:.4f}$)")
    ax.set_xlabel(r"iteration $k$"); ax.set_ylabel(r"optimality gap")
    ax.set_title(rf"{tag}  $\Psi_\star={Pstar:g}$", loc="left")
    ax.set_ylim(1e-9 if Pstar == 0 else 1e-6, 300)
axs[0].legend(loc="lower left", frameon=True, framealpha=0.95, edgecolor="#cccccc")
save_fig(fig, "figure1_example1_gd_bounds")

# ---- Figure 2: Theorem 3 sandwich vs nu at step k=0, omega=0.25
P, G = make_quad(1.0); traj = gd[1.0][1]
nus = np.linspace(0.1, 3.0, 59)
L_, M_, R_, R0_ = zip(*[thm3(P, traj[0], traj[1], 0.25, vs, nu) for nu in nus])
fig, ax = plt.subplots(figsize=(7.2, 5.2))
ax.fill_between(nus, L_, R_, color=BLUE, alpha=0.08, lw=0)
ax.plot(nus, R0_, color=GREY, ls=":", lw=2, label=r"right bound with $\varsigma=0$")
ax.plot(nus, R_, color=VERM, ls="--", label=r"right bound (Theorem 3.9)")
ax.plot(nus, M_, color="black", lw=2.2, label=r"fractional mean $\mathcal{M}_\nu$")
ax.plot(nus, L_, color=BLUE, ls="-.", label=r"left bound (Theorem 3.9)")
ax.set_xlabel(r"fractional order $\nu$"); ax.set_ylabel(r"value")
ax.set_title(r"Step $k=0$,  $\omega=0.25$,  $\varsigma=0.5$,  $\Lambda=6$", loc="left")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=12.5, frameon=False)
save_fig(fig, "figure2_example1_fractional_hh")

print("figures written")
