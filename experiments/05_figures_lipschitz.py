"""Figures 4 and 5 (Examples 5.3 and 5.4).  Run after 04_lipschitz_perturbations.py.

Output:  results/figures/figure4_example3_nonconvex.pdf
         results/figures/figure5_example4_sharpness.pdf
Time:    a few seconds.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # makes "skgd" importable without installing
from skgd.paths import DATA
from skgd.plotting import apply_style, save_fig
import numpy as np, json, matplotlib.pyplot as plt
apply_style(large=True)
BLUE, VERM, GREEN, PURP, GREY, BLACK = "#005AB4", "#D55E00", "#009E73", "#7A3E9D", "#8C8C8C", "black"
COLS = [BLUE, VERM, GREEN, PURP, BLACK]
runs = np.load(DATA / "example3_runs.npy", allow_pickle=True)
S = json.load(open(DATA / "summary_section4.1.json"))
A = 0.1
P = lambda a, b: a*a + b*b + A*(2 - np.cos(2*np.pi*a) - np.cos(2*np.pi*b))

# ---------------- Figure 7: Rastrigin-type function, GD paths and envelope bound
fig, axs = plt.subplots(1, 2, figsize=(12, 5.0))
ax = axs[0]
g = np.linspace(-3.8, 3.8, 500); Xg, Yg = np.meshgrid(g, g)
cs = ax.contour(Xg, Yg, P(Xg, Yg), levels=[0.2, 0.6, 1.2, 2.5, 4.5, 7, 10, 14, 18], colors=GREY, linewidths=0.9)
for r, col in zip(runs, COLS):
    tr = np.array(r["traj"]); ax.plot(tr[:, 0], tr[:, 1], "-o", color=col, ms=3.5, lw=1.6)
    ax.plot([tr[0, 0]], [tr[0, 1]], "s", color=col, ms=8)
ax.plot([0], [0], "*", color=VERM, ms=16, zorder=5)
ax.set_aspect("equal"); ax.set_xlabel(r"$\xi_1$"); ax.set_ylabel(r"$\xi_2$")
ax.set_title("(a)  gradient descent paths (squares = starts)", loc="left")
ax = axs[1]
for r, col in zip(runs, COLS):
    k = np.arange(len(r["gap"])); gap = np.maximum(np.array(r["gap"]), 1e-17)
    lab = rf"start $({r['x0'][0]:g},\,{r['x0'][1]:g})$"
    ax.semilogy(k, gap, color=col, lw=2.0, label=lab)
    ax.semilogy(k, r["env"], color=col, lw=1.4, ls="--")
ax.axhline(S["bias_infimum"], color=GREY, ls=":", lw=1.4)
ax.text(40, S["bias_infimum"]*0.25, r"level $\lambda_{\Omega}^{2}/\varsigma_{\Phi}$ (dotted)", ha="center", fontsize=11, color="#555555")
ax.set_xlabel(r"iteration $k$"); ax.set_ylabel(r"$\Psi(\xi_k)-\Psi_\star$")
ax.set_title("(b)  gap (solid) and bound of Corollary 4.4 (dashed)", loc="left"); ax.set_ylim(1e-17, 60)
ax.legend(loc="lower left", fontsize=10, frameon=True, framealpha=0.95, edgecolor="#cccccc")
save_fig(fig, "figure4_example3_nonconvex")

# ---------------- Figure 8: sharpness family
s, L, j = 1.0, 1.0, 2
l = L/(2*s*(2*np.pi*j + np.pi/2)); xc = L/(2*s)
f = lambda x: s*x*x + L*l*np.cos(x/l)
x = np.linspace(-0.75, 0.75, 6000); fs = np.min(f(np.linspace(-1, 1, 400001)))
fig, ax = plt.subplots(figsize=(7.6, 4.6))
ax.plot(x, f(x) - fs, color=BLUE, lw=1.8, label=r"$\Psi_j(\xi)-\Psi_\star$,  $j=2$")
ax.plot([xc], [f(xc) - fs], "o", color=VERM, ms=10, zorder=5, label=r"stationary point $\xi_\circ=\lambda_\Omega/(2\varsigma_\Phi)$")
ax.axhline(L**2/(4*s), color=GREY, ls=":", lw=1.6, label=r"$\lambda_\Omega^2/(4\varsigma_\Phi)$  (lower limit, Prop. 4.5)")
ax.axhline(L**2/s, color=GREEN, ls="--", lw=1.6, label=r"$\lambda_\Omega^2/\varsigma_\Phi$  (our level)")
ax.set_xlabel(r"$\xi$"); ax.set_ylabel("value"); ax.set_ylim(-0.02, 1.15)
ax.legend(loc="upper center", fontsize=10.5, frameon=True, framealpha=0.95, edgecolor="#cccccc")
ax.set_title(r"Gradient descent started at $\xi_\circ$ never moves", loc="left")
save_fig(fig, "figure5_example4_sharpness")
print("ok")
