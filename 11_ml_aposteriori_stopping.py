"""Section 6.3: the a posteriori bound of Corollary 3.13 as a stopping rule.  Run after 10_ml_noisy_data.py.

From the PL-type bound (Theorem 3.4):
    Psi(xi) - Psi_*  <=  C(xi) = ((Theta - Upsilon) Psi(xi) + |grad Psi(xi)|^2 / (4 varsigma)) / Theta.
C(xi) needs only the loss and the gradient, which are known during training; Psi_* is not needed.
The script checks C(xi) >= true gap at every epoch of both experiments and compares three stopping
epochs for omega = 0: the true one, the one given by C, and the count fixed in advance (Remark 3.14(iii)).

Output:  results/figures/figure9_aposteriori_bound.pdf
         results/tables/table10_stopping_epochs.tex
         results/data/aposteriori_bound.json, aposteriori_bound_data.npz
Time:    about 1 minute.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # makes "skgd" importable without installing
from skgd.paths import FIG, TAB, DATA
from skgd.plotting import apply_style, save_fig
import numpy as np, json
from numpy.polynomial import legendre as Lg
from scipy.optimize import minimize
Th = lambda w: 1+w; Up = lambda w: 1-w; OM = [0.0, 0.25, 0.5]

def run(name, P, G, Lam, vs, Ps, x0, K):
    x = x0.copy(); loss = []; g2 = []
    for _ in range(K+1):
        g = G(x); loss.append(P(x)); g2.append(g@g); x = x - g/Lam
    loss = np.array(loss); g2 = np.array(g2); gap = loss - Ps
    out = {"name": name, "Psistar": Ps, "Lambda": Lam, "varsigma": vs}
    for w in OM:
        ell = (Up(w)*loss - g2/(4*vs))/Th(w)
        C = loss - ell
        Crun = loss - np.maximum.accumulate(ell)
        assert np.all(C >= gap - 1e-12) and np.all(Crun >= gap - 1e-12), "a posteriori bound violated"
        good = gap > 1e-13
        out[f"w{w}"] = dict(C_over_gap_min=float(np.min(C[good]/gap[good])), C_over_gap_max=float(np.max(C[good]/gap[good])),
                           C_final=float(C[-1]), Crun_final=float(Crun[-1]), gap_final=float(gap[-1]),
                           C_floor=float((Th(w)-Up(w))*Ps/Th(w)))
    # stopping-rule comparison for omega = 0
    rho = 1 - 2*vs/Lam
    C0 = g2/(4*vs); rows = []
    for tol in [1e-3, 1e-6, 1e-9]:
        true_k = int(np.argmax(gap <= tol)) if np.any(gap <= tol) else None
        cert_k = int(np.argmax(C0 <= tol)) if np.any(C0 <= tol) else None
        # a-priori count from Theorem 3.6 using only the computable bound C0[0] on e0
        prior_k = int(np.ceil(np.log(tol/C0[0])/np.log(rho)))
        rows.append(dict(tol=tol, true=true_k, aposteriori=cert_k, apriori=prior_k))
    out["stopping_w0"] = rows; out["rho0"] = rho
    return out, loss, gap, g2

res = []
# ---- experiment 1: Mittag-Leffler, exact data (Section 6.1)
import mpmath as mp
mp.mp.dps = 40; alpha = 0.7
def MLf(a, z): return float(mp.nsum(lambda k: mp.mpf(z)**k/mp.gamma(a*k+1), [0, mp.inf]))
T = np.linspace(0, 5.0, 200); U = np.array([MLf(alpha, -(t**alpha)) for t in T])
Phi = Lg.legvander(2*T**alpha/5**alpha - 1, 8); Gm = Phi.T@Phi/len(T); g0 = Phi.T@U/len(T)
ev = np.linalg.eigvalsh(Gm); xs = np.linalg.solve(Gm, g0)
P2 = lambda x: 0.5*np.mean((Phi@x - U)**2); G2 = lambda x: Gm@x - g0
r1, l1, e1, g1 = run("mittag_leffler_exact", P2, G2, ev[-1], ev[0]/2, P2(xs), np.zeros(9), 600); res.append(r1)
# ---- experiment 2: Mittag-Leffler, noisy data with gross errors, Huber loss (Section 6.2)
D = np.load(DATA / "ml_noisy_data.npz"); Y = D["Y"]; S2 = json.load(open(DATA / "summary_ml_noisy.json"))
dl, vp = S2["delta"], S2["varpi"]
hub = lambda r: np.where(np.abs(r) <= dl, 0.5*r*r, dl*(np.abs(r) - 0.5*dl))
P3 = lambda x: float(np.mean(hub(Phi@x - Y)) + 0.5*vp*x@x)
G3 = lambda x: Phi.T@np.clip(Phi@x - Y, -dl, dl)/len(T) + vp*x
r2, l2, e2, g2_ = run("mittag_leffler_noisy", P3, G3, S2["Lambda"], S2["varsigma"], S2["Psistar"], np.zeros(9), 6000); res.append(r2)
print(json.dumps(res, indent=1, default=float))
np.savez(DATA / "aposteriori_bound_data.npz", l1=l1, e1=e1, g1=g1, l2=l2, e2=e2, g2=g2_)
json.dump(res, open(DATA / "aposteriori_bound.json", "w"), indent=1, default=float)

# Table 10: stopping epochs for omega = 0
rows = []
for r_, sec in ((r1, "sec:mlclean"), (r2, "sec:mlnoisy")):
    for d in r_["stopping_w0"]:
        rows.append(f"Section~\\ref{{{sec}}} & $10^{{{int(round(np.log10(d['tol'])))}}}$ & "
                    f"{d['true']:,} & {d['aposteriori']:,} & {d['apriori']:,} \\\\".replace(",", "{,}"))
open(TAB / "table10_stopping_epochs.tex", "w").write("\n".join(rows))

# ---------------- figure: a posteriori bound vs true gap
import matplotlib.pyplot as plt
apply_style()
BLUE, VERM, GREEN = "#005AB4", "#D55E00", "#009E73"; COLS = {0.0: BLUE, 0.25: VERM, 0.5: GREEN}
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
for ax, (lo, ga, gg), r, tag, vs, kmax in [(axs[0], (l1, e1, g1), r1, "(a)  exact data (Section 6.1)", ev[0]/2, 600),
                                            (axs[1], (l2, e2, g2_), r2, "(b)  noisy data (Section 6.2)", S2["varsigma"], 1000)]:
    lo, ga, gg = lo[:kmax+1], ga[:kmax+1], gg[:kmax+1]
    ks = np.arange(len(lo)); fl = 1e-16
    ax.semilogy(ks, np.maximum(ga, fl), color="black", lw=2.4, label=r"true gap $\Psi(\xi_k)-\Psi_\star$")
    for w, ls in zip(OM, ["-", "--", "-."]):
        C = lo - (Up(w)*lo - gg/(4*vs))/Th(w)
        ax.semilogy(ks, np.maximum(C, fl), color=COLS[w], ls=ls, label=rf"a posteriori bound, $\omega={w:g}$")
    ax.axhline(1e-6, color="#777777", lw=1, ls=":")
    ks_stop = [s["aposteriori"] for s in r["stopping_w0"] if s["tol"] == 1e-6][0]
    ax.plot([ks_stop], [1e-6], "o", color=BLUE, ms=8, zorder=5)
    ax.annotate(rf"stop at $k={ks_stop}$" + "\n" + r"($\varepsilon=10^{-6}$)", xy=(ks_stop, 1e-6), xytext=(ks_stop+kmax/15, 1e-3),
                fontsize=10.5, arrowprops=dict(arrowstyle="->", lw=1))
    ax.set_xlabel(r"epoch $k$"); ax.set_ylabel("value"); ax.set_title(tag, loc="left"); ax.set_ylim(1e-16, 10)
axs[0].legend(loc="lower left", frameon=True, framealpha=0.95, edgecolor="#cccccc")
save_fig(fig, "figure9_aposteriori_bound")
print("figure written")
