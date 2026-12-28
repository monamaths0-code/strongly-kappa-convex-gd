"""Figure 6 (Example 5.5).  Run after 06_nonconvex_every_scale.py.

Output:  results/figures/figure6_example5_every_scale.pdf
Time:    a few seconds.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # makes "skgd" importable without installing
from skgd.paths import DATA
from skgd.plotting import apply_style, save_fig
import numpy as np, json, matplotlib.pyplot as plt
S = json.load(open(DATA / "summary_section4.2.json")); R = json.load(open(DATA / "example5_runs.json"))["runs"]
apply_style(large=True)
BLUE, VERM, GREEN, PURP, GREY, BLACK = "#005AB4", "#D55E00", "#009E73", "#7A3E9D", "#8C8C8C", "black"
c = S["c"]; Lam = S["Lambda"]
fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
ax = axs[0]
s = np.linspace(-9, 9, 6000); u = 2*s                     # s = ln r, u = ln r^2
h = 2 + c*(6*np.cos(u) - 2*np.sin(u))
ax.plot(s, h, color=BLUE, label=r"radial second derivative of $\Psi$")
ax.fill_between(s, h, 0, where=h < 0, color=VERM, alpha=0.35, lw=0, label="negative curvature")
ax.axhline(0, color=BLACK, lw=1)
ax.plot(s, 1 + c*np.sin(u), color=GREEN, ls="--", label=r"$\Psi(\xi)/\|\xi\|^{2}$")
ax.set_xlabel(r"$\ln\|\xi\|$"); ax.set_ylabel("value")
ax.set_title(r"(a)  nonconvex at every scale ($c=0.5$)", loc="left")
ax.legend(loc="upper center", ncol=3, fontsize=9.5, frameon=True, framealpha=0.95, edgecolor="#cccccc", bbox_to_anchor=(0.5, 1.0))
ax.set_ylim(-1.6, 7.2)
ax = axs[1]
rho = S["rho"]["0.5,0.15"]; K = 100; k = np.arange(K+1)
for r, col in zip(R, [BLUE, VERM, GREEN, PURP, BLACK]):
    g = np.array(r["gap"][:K+1])
    ax.semilogy(k, g, color=col, label=rf"start $({r['x0'][0]:g},\,{r['x0'][1]:g})$")
    ax.semilogy(k, rho**k*g[0], color=col, ls="--", lw=1.3)
ax.set_xlabel(r"iteration $k$"); ax.set_ylabel(r"$\Psi(\xi_k)-\Psi_\star$")
ax.set_title(r"(b)  gap (solid) and bound $\varrho^{k}(\Psi(\xi_0)-\Psi_\star)$ (dashed)", loc="left")
ax.legend(loc="lower left", fontsize=9.5, frameon=True, framealpha=0.95, edgecolor="#cccccc")
save_fig(fig, "figure6_example5_every_scale")
print("ok")
