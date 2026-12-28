"""Example 5.2 (non-quadratic function), Figure 3.

Psi(xi) = ln cosh xi_1 + ln cosh xi_2 + xi_1^2/2 + 2 xi_2^2 + 1.
Hessian = diag(1 + sech^2 xi_1, 4 + sech^2 xi_2), so varsigma = 0.5, Lambda = 5, xi_* = 0, Psi_* = 1.

Output:  results/figures/figure3_example2_nonquadratic.pdf
         results/data/example2_theorem3.6.csv, example2_theorem3.9.csv
Time:    about 1 minute.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # makes "skgd" importable without installing
from skgd.paths import FIG, TAB, DATA
from skgd.plotting import apply_style, save_fig
import numpy as np, csv, os
from scipy.integrate import quad
import matplotlib.pyplot as plt

rng = np.random.default_rng(11)

def kap(t, w):   return t + w*t*(1-t)
def Theta(w):    return 1 + w
def Upsilon(w):  return 1 - w

lncosh = lambda x: np.logaddexp(x, -x) - np.log(2.0)
def P(x):  x = np.asarray(x, float); return float(np.sum(lncosh(x)) + 0.5*x[0]**2 + 2*x[1]**2 + 1.0)
def G(x):  x = np.asarray(x, float); return np.tanh(x) + np.array([1.0, 4.0])*x
vs, Lam, Pstar = 0.5, 5.0, 1.0

# ---- constants: check Hessian bounds on a grid
g = np.linspace(-30, 30, 200001)
sech2 = 1/np.cosh(g)**2
print(f"H11 range [{(1+sech2).min():.6f},{(1+sech2).max():.6f}], H22 range [{(4+sech2).min():.6f},{(4+sech2).max():.6f}] -> mu=1, Lambda=5")

# ---- definition, Lemma, Theorem 1 on random points
n = 200000
X = rng.normal(size=(n, 2))*4; Y = rng.normal(size=(n, 2))*4; T = rng.uniform(size=n)
PX = np.sum(lncosh(X), 1) + 0.5*X[:,0]**2 + 2*X[:,1]**2 + 1
PY = np.sum(lncosh(Y), 1) + 0.5*Y[:,0]**2 + 2*Y[:,1]**2 + 1
Z = T[:, None]*X + (1-T[:, None])*Y
PZ = np.sum(lncosh(Z), 1) + 0.5*Z[:,0]**2 + 2*Z[:,1]**2 + 1
GX = np.tanh(X) + X*np.array([1.0, 4.0])
D2 = np.sum((X-Y)**2, 1)
for w in [0, .25, .5]:
    dfn = np.max(PZ - (kap(T, w)*PX + kap(1-T, w)*PY - vs*T*(1-T)*D2))
    lem = np.max((Upsilon(w)*PX + np.sum(GX*(Y-X), 1) + vs*D2) - Theta(w)*PY)
    t1  = np.min(np.sum(GX**2, 1) - 4*vs*(Upsilon(w)*PX - Theta(w)*Pstar))
    print(f"omega={w}: def max(lhs-rhs)={dfn:.2e}  lemma max viol={lem:.2e}  Thm1 min slack={t1:.2e}")
    assert dfn <= 1e-9 and lem <= 1e-9 and t1 >= -1e-9

# ---- Theorem 2: GD with step 1/Lambda
K = 30; x = np.array([3.0, -2.0]); traj = [x.copy()]; vals = [P(x)]
for _ in range(K):
    x = x - G(x)/Lam; traj.append(x.copy()); vals.append(P(x))
traj = np.array(traj); e = np.array(vals) - Pstar; ks = np.arange(K+1)
def bound(w):
    rho = 1 - 2*vs*Upsilon(w)/Lam
    bias = (Theta(w)-Upsilon(w))*Pstar/Upsilon(w)
    return rho**ks*e[0] + (1-rho**ks)*bias, rho**ks*e[0] + bias, rho
for w in [0, .25, .5]:
    ex, st, rho = bound(w)
    assert np.all(e <= ex + 1e-12) and np.all(ex <= st + 1e-12)
    print(f"Thm2 omega={w}: rho={rho:.4f}  OK  (min margin {np.min(ex-e):.3e})")
# empirical contraction ratio
ratios = e[1:]/e[:-1]
print("empirical gap ratios e_{k+1}/e_k:", np.round(ratios[[0,1,2,5,10,20,29]], 4), " final gap", e[-1])

# ---- Theorem 3 along GD steps
def frac_mid(phi, nu):
    f = lambda t: phi(t) + phi(1-t)
    val, _ = quad(f, 0, 1, weight='alg', wvar=(nu-1, 0), limit=200, epsabs=1e-13, epsrel=1e-13)
    return nu/2*val
def K_nu(w, nu): return 1 + 2*w*nu/((nu+1)*(nu+2))
def thm3(a, b, w, nu, vsig=vs):
    d = b - a; d2 = d@d; phi = lambda t: P(a + t*d); h12 = kap(.5, w)
    left = P((a+b)/2)/(2*h12) + vsig*d2*(nu**2-nu+2)/(8*h12*(nu+1)*(nu+2))
    right = K_nu(w, nu)*(P(a)+P(b))/2 - vsig*nu*d2/((nu+1)*(nu+2))
    right0 = K_nu(w, nu)*(P(a)+P(b))/2
    return left, frac_mid(phi, nu), right, right0
rows3 = []; viol = 0; cnt = 0
for k in range(K):
    for nu in [0.25, 0.5, 1.0, 1.5, 2.0, 3.0]:
        for w in [0.0, 0.25, 0.5]:
            l, m, r, r0 = thm3(traj[k], traj[k+1], w, nu); cnt += 1
            viol += not (l <= m + 1e-12 and m <= r + 1e-12)
            if k in (0, 1, 5) and nu in (0.5, 1.0, 3.0) and w in (0.0, 0.25):
                rows3.append([k, nu, w, l, m, r, r0])
print(f"Thm3: {viol} violations out of {cnt}")
assert viol == 0

# ---- tables
with open(DATA / "example2_theorem3.6.csv", "w", newline="") as fh:
    wr = csv.writer(fh)
    wr.writerow(["k", "xi_k_1", "xi_k_2", "Psi(xi_k)", "gap", "bound_w0", "bound_w0.25", "bound_w0.5"])
    B = [bound(w)[0] for w in [0, .25, .5]]
    for k in [0, 1, 2, 5, 10, 15, 20, 30]:
        wr.writerow([k, f"{traj[k,0]:.6f}", f"{traj[k,1]:.6f}", f"{vals[k]:.6f}", f"{e[k]:.6e}"]
                    + [f"{b[k]:.6e}" for b in B])
with open(DATA / "example2_theorem3.9.csv", "w", newline="") as fh:
    wr = csv.writer(fh); wr.writerow(["k", "nu", "omega", "left", "middle", "right", "right_varsigma0"])
    for r_ in rows3: wr.writerow([r_[0], r_[1], r_[2]] + [f"{v:.6f}" for v in r_[3:]])

# ---- figure (same style as Figures 1-3)
apply_style()
BLUE, VERM, GREEN, GREY = "#005AB4", "#D55E00", "#009E73", "#8C8C8C"
COLS = {0: BLUE, .25: VERM, .5: GREEN}

fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
ax = axs[0]
ax.semilogy(ks, e, color="black", marker="o", ms=4.5, lw=1.6, label=r"GD gap $\Psi(\xi_k)-\Psi_\star$")
for w, ls in zip([0, .25, .5], ["-", "--", "-."]):
    ex, _, rho = bound(w)
    ax.semilogy(ks, ex, color=COLS[w], ls=ls, label=rf"Theorem 3.6, $\omega={w}$  ($\varrho={rho:.3f}$)")
ax.set_xlabel(r"iteration $k$"); ax.set_ylabel(r"optimality gap")
ax.set_title(r"(a)  Theorem 3.6,  $\varsigma=0.5$,  $\Lambda=5$", loc="left")
ax.legend(loc="lower left", frameon=True, framealpha=0.95, edgecolor="#cccccc")

ax = axs[1]
nus = np.linspace(0.1, 3.0, 59)
L_, M_, R_, R0_ = zip(*[thm3(traj[0], traj[1], 0.25, nu) for nu in nus])
ax.fill_between(nus, L_, R_, color=BLUE, alpha=0.08, lw=0)
ax.plot(nus, R0_, color=GREY, ls=":", lw=2, label=r"right bound with $\varsigma=0$")
ax.plot(nus, R_, color=VERM, ls="--", label=r"right bound (Theorem 3.9)")
ax.plot(nus, M_, color="black", lw=2.2, label=r"fractional mean $\mathcal{M}_\nu$")
ax.plot(nus, L_, color=BLUE, ls="-.", label=r"left bound (Theorem 3.9)")
ax.set_xlabel(r"fractional order $\nu$"); ax.set_ylabel(r"value")
ax.set_title(r"(b)  Theorem 3.9,  step $k=0$,  $\omega=0.25$", loc="left")
ax.set_ylim(6.2, 12.3)
ax.legend(loc="lower center", ncol=1, fontsize=11.5, frameon=True, framealpha=0.95, edgecolor="#cccccc")
save_fig(fig, "figure3_example2_nonquadratic")
print("Example 2 figure + tables written")
