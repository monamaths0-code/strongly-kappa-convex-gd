"""Section 6.2: the same Legendre neural network learns the Mittag-Leffler curve from noisy data.

Data:    theta(chi_i) + Gaussian noise (sd 0.01); 10 of the 200 points get a gross error.
         Fixed random seed 2026, so the data are the same on every computer.
Loss:    Huber loss with delta = 0.02 plus the regularization (varpi/2)|xi|^2, varpi = 1e-3.
         Strong convexity comes from the regularization alone: varsigma = varpi/2.
Training: 6,000 epochs of gradient descent (3.4) with step 1/Lambda.

Output:  results/figures/figure8_ml_noisy_data.pdf
         results/tables/table9_ml_noisy_training.tex
         results/data/ml_noisy_training.csv, summary_ml_noisy.json, ml_noisy_data.npz  (used by 11, 12)
Time:    about 3 minutes.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # makes "skgd" importable without installing
from skgd.paths import FIG, TAB, DATA
from skgd.plotting import apply_style, save_fig
import numpy as np, mpmath as mp, os, json, csv, sys
from numpy.polynomial import legendre as Lg
from scipy.integrate import quad

mp.mp.dps = 40
alpha, m, Tmax, d, K = 0.7, 200, 5.0, 8, 6000
delta, vp, sd, n_out = 0.02, 1e-3, 0.01, 10
Smax = Tmax**alpha
def ML(a, z): return float(mp.nsum(lambda k: mp.mpf(z)**k/mp.gamma(a*k+1), [0, mp.inf]))
feat = lambda t: Lg.legvander(2*np.asarray(t)**alpha/Smax - 1, d)

# ---- data (same grid and network as the clean experiment)
T = np.linspace(0, Tmax, m); U = np.array([ML(alpha, -(t**alpha)) for t in T]); Phi = feat(T)
rng = np.random.default_rng(2026)
Y = U + sd*rng.normal(size=m)
out_idx = np.sort(rng.choice(np.arange(5, m), size=n_out, replace=False))
Y[out_idx] += rng.choice([-1, 1], size=n_out)*rng.uniform(0.15, 0.30, size=n_out)
Tt = np.linspace(0.005, Tmax-0.005, 500); Ut = np.array([ML(alpha, -(t**alpha)) for t in Tt]); Pt = feat(Tt)

# ---- loss
def hub(r):  a = np.abs(r); return np.where(a <= delta, 0.5*r*r, delta*(a - 0.5*delta))
def dhub(r): return np.clip(r, -delta, delta)
P  = lambda x: float(np.mean(hub(Phi@x - Y)) + 0.5*vp*x@x)
Gr = lambda x: Phi.T@dhub(Phi@x - Y)/m + vp*x
Gm = Phi.T@Phi/m
Lam = np.linalg.eigvalsh(Gm)[-1] + vp; vs = vp/2

# ---- exact minimiser: quasi-Newton, then active-set Newton (exact for a piecewise quadratic loss)
from scipy.optimize import minimize
x = minimize(P, np.zeros(d+1), jac=Gr, method="L-BFGS-B",
             options=dict(gtol=1e-14, ftol=1e-16, maxiter=100000, maxcor=30)).x
for it in range(50):
    r = Phi@x - Y; S = np.abs(r) <= delta
    A = Phi[S].T@Phi[S]/m + vp*np.eye(d+1)
    b = Phi[S].T@Y[S]/m - Phi[~S].T@(delta*np.sign(r[~S]))/m
    xn = np.linalg.solve(A, b)
    if np.array_equal(np.abs(Phi@xn - Y) <= delta, S): x = xn; break
    x = xn
xs = x; Ps = P(xs); gnorm_s = np.linalg.norm(Gr(xs))
print(f"Psi*={Ps:.6e}  |grad Psi(xi*)|={gnorm_s:.1e}  Lambda={Lam:.6f}  varsigma={vs}  inliers={S.sum()}")
assert gnorm_s < 1e-13

# least-squares ridge fit on the same noisy data, for comparison of robustness
xls = np.linalg.solve(Gm + vp*np.eye(d+1), Phi.T@Y/m)
err_h, err_ls = np.max(np.abs(Pt@xs - Ut)), np.max(np.abs(Pt@xls - Ut))
rms_h, rms_ls = np.sqrt(np.mean((Pt@xs - Ut)**2)), np.sqrt(np.mean((Pt@xls - Ut)**2))
print(f"test error vs exact curve: Huber max {err_h:.4f} rms {rms_h:.4f} | least squares max {err_ls:.4f} rms {rms_ls:.4f}")

kap = lambda t, w: t + w*t*(1-t); Th = lambda w: 1+w; Up = lambda w: 1-w; OM = [0.0, 0.25, 0.5]
rho = {w: 1 - 2*vs*Up(w)/Lam for w in OM}
bias = {w: (Th(w)-Up(w))*Ps/Up(w) for w in OM}
def bound(e0, k, w): return rho[w]**k*e0 + (1-rho[w]**k)*bias[w]

# ---- gradient descent
x = np.zeros(d+1); tr = [x.copy()]
for _ in range(K): x = x - Gr(x)/Lam; tr.append(x.copy())
tr = np.array(tr); loss = np.array([P(v) for v in tr]); e = loss - Ps; ks = np.arange(K+1)
g2 = np.array([Gr(v)@Gr(v) for v in tr])
terr = np.array([np.max(np.abs(Pt@v - Ut)) for v in tr])

# ---- checks
rng2 = np.random.default_rng(7); cnt = {}; n = 20000
v_def = v_lem = v_pl = 0
for _ in range(n):
    a = rng2.normal(size=d+1); b = rng2.normal(size=d+1); t = rng2.uniform()
    Pa, Pb, ga = P(a), P(b), Gr(a)
    for w in OM:
        v_def += P(t*a+(1-t)*b) > kap(t, w)*Pa + kap(1-t, w)*Pb - vs*t*(1-t)*np.sum((a-b)**2) + 1e-12
        v_lem += Th(w)*Pb < Up(w)*Pa + ga@(b-a) + vs*np.sum((b-a)**2) - 1e-12
        v_pl  += ga@ga < 4*vs*(Up(w)*Pa - Th(w)*Ps) - 1e-12
cnt["def"] = (3*n, int(v_def)); cnt["lemma"] = (3*n, int(v_lem)); cnt["pl_random"] = (3*n, int(v_pl))
tol = 1e-15
cnt["pl_traj"] = (3*(K+1), int(sum(np.sum(g2 < 4*vs*(Up(w)*loss - Th(w)*Ps) - tol) for w in OM)))
cnt["gd"] = (3*(K+1), int(sum(np.sum(e > bound(e[0], ks, w) + tol) for w in OM)))

def frac_mid(phi, nu):
    val, _ = quad(lambda t: phi(t)+phi(1-t), 0, 1, weight='alg', wvar=(nu-1, 0), limit=400, epsabs=0, epsrel=1e-12)
    return nu/2*val
Knu = lambda w, nu: 1 + 2*w*nu/((nu+1)*(nu+2))
def thm3(a, b, w, nu):
    dl = b-a; d2 = dl@dl; h = kap(.5, w); phi = lambda t: P(a + t*dl)
    L = phi(.5)/(2*h) + vs*d2*(nu**2-nu+2)/(8*h*(nu+1)*(nu+2))
    R0 = Knu(w, nu)*(phi(0)+phi(1))/2
    return L, frac_mid(phi, nu), R0 - vs*nu*d2/((nu+1)*(nu+2)), R0
v3 = t3 = vc = 0; rel = 1e-9
for k in range(60):
    for nu in [0.25, 0.5, 1.0, 1.5, 2.0, 3.0]:
        for w in OM:
            L, M, R, _ = thm3(tr[k], tr[k+1], w, nu); t3 += 1
            v3 += not (L <= M*(1+rel) and M <= R*(1+rel))
            gk = Gr(tr[k]); rhs = Knu(w, nu)*(Ps + bound(e[0], k, w)) - vs*nu*(gk@gk)/(Lam**2*(nu+1)*(nu+2))
            vc += M > rhs*(1+rel)
cnt["hh"] = (t3, int(v3)); cnt["cor"] = (t3, int(vc))
print("checks (total, violations):", cnt)
assert all(v == 0 for _, v in cnt.values())

# ---- tables
def sci(v, dgt=3):
    if v == 0: return "$0$"
    ex = int(np.floor(np.log10(abs(v)))); mnt = v/10**ex
    return f"${v:.4f}$" if -2 <= ex <= 2 else f"${mnt:.{dgt}f}\\times10^{{{ex}}}$"
rows = [f"{k} & {sci(loss[k])} & {sci(e[k])} & " + " & ".join(sci(bound(e[0], k, w)) for w in OM)
        + f" & {sci(g2[k])} & {sci(4*vs*e[k])} \\\\" for k in [0, 100, 200, 300, 400, 500, 600, 700]]
open(TAB / "table9_ml_noisy_training.tex", "w").write("\n".join(rows))
with open(DATA / "ml_noisy_training.csv", "w", newline="") as fh:
    wr = csv.writer(fh); wr.writerow(["k", "loss", "gap", "bound_w0", "bound_w0.25", "bound_w0.5", "grad_sq", "max_test_error"])
    for k in ks: wr.writerow([k, loss[k], e[k]] + [bound(e[0], k, w) for w in OM] + [g2[k], terr[k]])
good = e > 1e-14
summ = dict(delta=delta, varpi=vp, sd=sd, n_out=n_out, out_idx=out_idx.tolist(), varsigma=vs, Lambda=Lam, Psistar=Ps,
            rho=rho, bias=bias, loss0=loss[0], gap0=e[0], gapK=e[-1], inliers=int(S.sum()),
            err_huber=err_h, err_ls=err_ls, rms_huber=rms_h, rms_ls=rms_ls, test_err_final=terr[-1],
            pl_ratio_min_w0=float(np.min(g2[good]/(4*vs*e[good]))), ratio_tail=(e[501:506]/e[500:505]).tolist(), first_k_gap_below_1e12=int(np.argmax(e < 1e-12)),
            counts=cnt, total_checks=int(sum(t for t, _ in cnt.values())))
print(json.dumps(summ, indent=1, default=float)); json.dump(summ, open(DATA / "summary_ml_noisy.json", "w"), indent=1, default=float)
np.savez(DATA / "ml_noisy_data.npz", T=T, U=U, Y=Y, out_idx=out_idx, xs=xs, xls=xls, Tt=Tt, Ut=Ut, loss=loss, e=e, g2=g2, terr=terr)

# ---- figure
import matplotlib.pyplot as plt
apply_style()
BLUE, VERM, GREEN, GREY = "#005AB4", "#D55E00", "#009E73", "#8C8C8C"; COLS = {0.0: BLUE, .25: VERM, .5: GREEN}
Tf = np.linspace(0, Tmax, 600); Uf = np.array([ML(alpha, -(t**alpha)) for t in Tf]); Pf = feat(Tf)
inl = np.setdiff1d(np.arange(m), out_idx)

fig, axs = plt.subplots(2, 2, figsize=(11, 8.6)); axs = axs.ravel()
ax = axs[0]
ax.plot(T[inl], Y[inl], "o", color=GREY, ms=3, alpha=0.8, label="noisy measurements")
ax.plot(T[out_idx], Y[out_idx], "x", color="black", ms=7, mew=1.8, label="gross errors")
ax.plot(Tf, Uf, color="black", lw=5, alpha=0.25, label=r"exact $E_{0.7}(-\chi^{0.7})$")
ax.plot(Tf, Pf@xls, color=VERM, ls="--", label="least-squares fit")
ax.plot(Tf, Pf@xs, color=BLUE, label="Huber fit (this experiment)")
ax.set_xlabel(r"time $\chi$"); ax.set_ylabel(r"$\theta(\chi)$"); ax.set_title("(a)  data and learned curves", loc="left")
ax.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#cccccc")

ax = axs[1]
ax.semilogy(ks, e, color="black", lw=2.2, label="training loss gap")
for w, ls in zip(OM, ["-", "--", "-."]):
    ax.semilogy(ks, bound(e[0], ks, w), color=COLS[w], ls=ls, label=rf"Theorem 3.6, $\omega={w:g}$")
    if w > 0: ax.axhline(bias[w], color=COLS[w], lw=0.9, ls=":")
ax.set_xlabel(r"epoch $k$"); ax.set_ylabel(r"$\Psi(\xi_k)-\Psi_\star$"); ax.set_title("(b)  loss gap and bounds", loc="left")
ax.set_ylim(1e-15, 1); ax.legend(loc="lower left", frameon=True, framealpha=0.95, edgecolor="#cccccc")

ax = axs[2]
ax.semilogy(Tt, np.abs(Pt@xls - Ut), color=VERM, ls="--", label="least-squares fit")
ax.semilogy(Tt, np.abs(Pt@xs - Ut), color=BLUE, label="Huber fit")
ax.set_xlabel(r"time $\chi$"); ax.set_ylabel("absolute error on test points")
ax.set_title("(c)  error against the exact curve", loc="left"); ax.set_ylim(1e-6, 1)
ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.95, edgecolor="#cccccc")

ax = axs[3]
kk = ks[good]; ax.semilogy(kk, g2[good]/(4*vs*e[good]), color=BLUE); ax.axhline(1, color="black", lw=1.2)
ax.text(kk[-1]*0.97, 1.25, "Theorem 3.4 holds while the\ncurve stays above the line at 1", ha="right", va="bottom", fontsize=10.5)
ax.set_xlabel(r"epoch $k$"); ax.set_ylabel(r"$\|\nabla\Psi(\xi_k)\|^2 \,/\, 4\varsigma(\Psi(\xi_k)-\Psi_\star)$")
ax.set_title(r"(d)  PL-type ratio, $\omega=0$", loc="left"); ax.set_ylim(0.8, None)
save_fig(fig, "figure8_ml_noisy_data")
print("figure written")
