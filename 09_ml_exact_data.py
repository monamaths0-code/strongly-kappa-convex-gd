"""Section 6.1: a Legendre neural network learns the Mittag-Leffler relaxation curve from exact data.

    theta(chi) = E_alpha(-chi^alpha),  alpha = 0.7,  the solution of  ^C D^alpha theta = -theta, theta(0) = 1.

Network: chi -> s = chi^alpha -> fixed Legendre polynomials P_0..P_8 of the scaled s (hidden layer)
         -> linear output with trainable weights xi.
Loss:    Psi(xi) = (1/2m) sum_i (<eta_i, xi> - theta(chi_i))^2,  m = 200 points on [0, 5].
         Hessian G = Phi^T Phi / m, varsigma = lambda_min(G)/2, Lambda = lambda_max(G).
Training: 300 epochs of gradient descent (3.4) with step 1/Lambda.

Output:  results/figures/figure7_ml_exact_data.pdf
         results/tables/table7_ml_exact_training.tex, table8_ml_exact_theorem3.9.tex
         results/data/ml_exact_training.csv, summary_ml_exact.json
Time:    about 2 minutes.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # makes "skgd" importable without installing
from skgd.paths import FIG, TAB, DATA
from skgd.plotting import apply_style, save_fig
import numpy as np, mpmath as mp, os, json, csv
from numpy.polynomial import legendre as Lg
from scipy.integrate import quad
from scipy.special import erfcx
import matplotlib.pyplot as plt

mp.mp.dps = 40
alpha, m, Tmax, d, K = 0.7, 200, 5.0, 8, 300
Smax = Tmax**alpha
def ML(a, z): return float(mp.nsum(lambda k: mp.mpf(z)**k/mp.gamma(a*k+1), [0, mp.inf]))

# ---- validation of the Mittag-Leffler routine against closed forms
tt = np.array([0.1, 1.0, 3.0, 5.0])
err1 = max(abs(ML(1.0, -x) - np.exp(-x)) for x in tt)                    # E_1(-t) = e^{-t}
err2 = max(abs(ML(0.5, -np.sqrt(x)) - erfcx(np.sqrt(x))) for x in tt)    # E_{1/2}(-z) = e^{z^2} erfc(z)
print(f"Mittag-Leffler routine: error vs e^-t = {err1:.1e}, vs erfcx = {err2:.1e}")

feat = lambda t: Lg.legvander(2*np.asarray(t)**alpha/Smax - 1, d)
T = np.linspace(0, Tmax, m); U = np.array([ML(alpha, -(t**alpha)) for t in T]); Phi = feat(T)
Tt = np.linspace(0, Tmax, 1001)[1::2][:500]            # 500 test points, none of them a training point
Tt = np.linspace(0.005, Tmax-0.005, 500)
Ut = np.array([ML(alpha, -(t**alpha)) for t in Tt]); Pt = feat(Tt)
assert len(np.intersect1d(np.round(T, 12), np.round(Tt, 12))) == 0

G = Phi.T@Phi/m; g0 = Phi.T@U/m
ev = np.linalg.eigvalsh(G); mu, Lam = ev[0], ev[-1]; vs = mu/2
P = lambda x: 0.5*np.mean((Phi@x - U)**2)
Gr = lambda x: G@x - g0
xs = np.linalg.solve(G, g0); Ps = P(xs)
print(f"m={m}, hidden neurons={d+1}, mu={mu:.6f}, varsigma={vs:.6f}, Lambda={Lam:.6f}, kappa={Lam/mu:.2f}, Psi*={Ps:.6e}")

kap = lambda t, w: t + w*t*(1-t); Th = lambda w: 1+w; Up = lambda w: 1-w; OM = [0.0, 0.25, 0.5]
rho = {w: 1 - 2*vs*Up(w)/Lam for w in OM}
def bound(e0, k, w): return rho[w]**k*e0 + (1-rho[w]**k)*(Th(w)-Up(w))*Ps/Up(w)

# ---- gradient descent
x = np.zeros(d+1); tr = [x.copy()]
for _ in range(K): x = x - Gr(x)/Lam; tr.append(x.copy())
tr = np.array(tr); loss = np.array([P(v) for v in tr]); e = loss - Ps; ks = np.arange(K+1)
g2 = np.array([Gr(v)@Gr(v) for v in tr])
terr = np.array([np.max(np.abs(Pt@v - Ut)) for v in tr]); trerr = np.array([np.max(np.abs(Phi@v - U)) for v in tr])

# ---- checks
rng = np.random.default_rng(5); cnt = {}
v_def = v_lem = v_pl = 0; n = 20000
for _ in range(n):
    a = rng.normal(size=d+1); b = rng.normal(size=d+1); t = rng.uniform()
    for w in OM:
        v_def += P(t*a+(1-t)*b) > kap(t, w)*P(a)+kap(1-t, w)*P(b)-vs*t*(1-t)*np.sum((a-b)**2)+1e-12
        v_lem += Th(w)*P(b) < Up(w)*P(a)+Gr(a)@(b-a)+vs*np.sum((b-a)**2)-1e-12
        v_pl  += Gr(a)@Gr(a) < 4*vs*(Up(w)*P(a)-Th(w)*Ps)-1e-12
cnt["def"] = (3*n, int(v_def)); cnt["lemma"] = (3*n, int(v_lem)); cnt["pl_random"] = (3*n, int(v_pl))
tol = 1e-17
cnt["pl_traj"] = (3*(K+1), int(sum(np.sum(g2 < 4*vs*(Up(w)*loss-Th(w)*Ps) - tol) for w in OM)))
cnt["gd"] = (3*(K+1), int(sum(np.sum(e > bound(e[0], ks, w) + tol) for w in OM)))

def frac_mid(phi, nu):
    val, _ = quad(lambda t: phi(t)+phi(1-t), 0, 1, weight='alg', wvar=(nu-1, 0), limit=200, epsabs=0, epsrel=1e-13)
    return nu/2*val
Knu = lambda w, nu: 1 + 2*w*nu/((nu+1)*(nu+2))
def thm3(a, b, w, nu):
    dl = b-a; d2 = dl@dl; h = kap(.5, w)
    # Psi is quadratic, so phi(tau) is evaluated exactly from its three coefficients (no cancellation)
    c0 = P(a); c1 = Gr(a)@dl; c2 = 0.5*dl@G@dl; phi = lambda t: c0 + c1*t + c2*t*t
    L = phi(.5)/(2*h) + vs*d2*(nu**2-nu+2)/(8*h*(nu+1)*(nu+2))
    R0 = Knu(w, nu)*(phi(0)+phi(1))/2
    return L, frac_mid(phi, nu), R0 - vs*nu*d2/((nu+1)*(nu+2)), R0
v3 = t3 = vc = 0; rel = 1e-10
for k in range(60):
    for nu in [0.25, 0.5, 1.0, 1.5, 2.0, 3.0]:
        for w in OM:
            L, M, R, _ = thm3(tr[k], tr[k+1], w, nu); t3 += 1
            v3 += not (L <= M*(1+rel) and M <= R*(1+rel))
            gk = Gr(tr[k]); rhs = Knu(w, nu)*(Ps+bound(e[0], k, w)) - vs*nu*(gk@gk)/(Lam**2*(nu+1)*(nu+2))
            vc += M > rhs*(1+rel)
cnt["hh"] = (t3, int(v3)); cnt["cor"] = (t3, int(vc))
print("checks (total, violations):", cnt)

# ---- tables
def sci(v, dgt=3):
    if v == 0: return "$0$"
    ex = int(np.floor(np.log10(abs(v)))); mnt = v/10**ex
    return f"${v:.4f}$" if -2 <= ex <= 2 else f"${mnt:.{dgt}f}\\times10^{{{ex}}}$"
rows = [f"{k} & {sci(loss[k])} & {sci(e[k])} & " + " & ".join(sci(bound(e[0], k, w)) for w in OM) + f" & {sci(terr[k])} \\\\"
        for k in [0, 10, 25, 50, 100, 150, 200, 300]]
open(TAB / "table7_ml_exact_training.tex", "w").write("\n".join(rows))
rows = []
for k in [0, 20]:
    for nu in [0.5, 1.0, 3.0]:
        for w in [0.0, 0.25]:
            L, M, R, R0 = thm3(tr[k], tr[k+1], w, nu)
            rows.append(f"{k} & {nu:g} & {w:g} & {sci(L)} & {sci(M)} & {sci(R)} & {sci(R0)} \\\\")
open(TAB / "table8_ml_exact_theorem3.9.tex", "w").write("\n".join(rows))
with open(DATA / "ml_exact_training.csv", "w", newline="") as fh:
    wr = csv.writer(fh); wr.writerow(["k", "loss", "gap", "bound_w0", "bound_w0.25", "bound_w0.5", "grad_sq", "max_test_error", "max_train_error"])
    for k in ks: wr.writerow([k, loss[k], e[k]] + [bound(e[0], k, w) for w in OM] + [g2[k], terr[k], trerr[k]])
ratio = (e[1:]/e[:-1])
summ = dict(alpha=alpha, m=m, neurons=d+1, mu=mu, varsigma=vs, Lambda=Lam, kappa=Lam/mu, Psistar=Ps, rho=rho,
            loss0=loss[0], gapK=e[-1], test_err_final=terr[-1], train_err_final=trerr[-1], test_err_opt=float(np.max(np.abs(Pt@xs-Ut))),
            ratio_mid=ratio[100:105].tolist(), rho_sq=rho[0.0]**2, bias={w: (Th(w)-Up(w))*Ps/Up(w) for w in OM},
            pl_ratio_min_w0=float(np.min(g2[:250]/(4*vs*e[:250]))), counts=cnt, ml_check=(err1, err2))
print(json.dumps(summ, indent=1, default=float)); json.dump(summ, open(DATA / "summary_ml_exact.json", "w"), indent=1, default=float)

# ---- figure
apply_style()
BLUE, VERM, GREEN, PURP, GREY = "#005AB4", "#D55E00", "#009E73", "#7A3E9D", "#8C8C8C"
COLS = {0.0: BLUE, .25: VERM, .5: GREEN}
Tf = np.linspace(0, Tmax, 600); Uf = np.array([ML(alpha, -(t**alpha)) for t in Tf]); Pf = feat(Tf)

fig, axs = plt.subplots(2, 2, figsize=(11, 8.6)); axs = axs.ravel()
ax = axs[0]
ax.plot(Tf, Uf, color="black", lw=5, alpha=0.25, label=r"exact $E_{0.7}(-\chi^{0.7})$")
for k, c, ls in [(5, GREY, ":"), (30, VERM, "--"), (300, BLUE, "-")]:
    ax.plot(Tf, Pf@tr[k], color=c, ls=ls, label=rf"network, epoch $k={k}$")
ax.set_xlabel(r"time $\chi$"); ax.set_ylabel(r"$\theta(\chi)$"); ax.set_title("(a)  learned curve", loc="left")
ax.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#cccccc")

ax = axs[1]
ax.semilogy(ks, e, color="black", lw=2.2, label=r"training loss gap")
for w, ls in zip(OM, ["-", "--", "-."]):
    ax.semilogy(ks, bound(e[0], ks, w), color=COLS[w], ls=ls, label=rf"Theorem 3.6, $\omega={w:g}$")
ax.set_xlabel(r"epoch $k$"); ax.set_ylabel(r"$\Psi(\xi_k)-\Psi_\star$"); ax.set_title("(b)  loss gap and bounds", loc="left")
ax.set_ylim(1e-21, 3); ax.legend(loc="lower left", frameon=True, framealpha=0.95, edgecolor="#cccccc")

ax = axs[2]
for k, c, ls in [(30, VERM, "--"), (100, GREEN, "-."), (300, BLUE, "-")]:
    ax.semilogy(Tt, np.abs(Pt@tr[k]-Ut), color=c, ls=ls, label=rf"epoch $k={k}$")
ax.set_xlabel(r"time $\chi$"); ax.set_ylabel("absolute error on test points")
ax.set_title("(c)  test error", loc="left"); ax.set_ylim(1e-9, 30)
ax.legend(loc="upper right", ncol=3, frameon=True, framealpha=0.95, edgecolor="#cccccc")
ax = axs[3]
ax.semilogy(ks[:251], g2[:251]/(4*vs*e[:251]), color=BLUE); ax.axhline(1, color="black", lw=1.2)
ax.text(245, 1.45, "Theorem 3.4 holds while the\ncurve stays above the line at 1", ha="right", va="bottom", fontsize=10.5)
ax.set_xlabel(r"epoch $k$"); ax.set_ylabel(r"$\|\nabla\Psi(\xi_k)\|^2 \,/\, 4\varsigma(\Psi(\xi_k)-\Psi_\star)$")
ax.set_title(r"(d)  PL-type ratio, $\omega=0$", loc="left"); ax.set_ylim(0.8, None)
save_fig(fig, "figure7_ml_exact_data")
print("figure written")
