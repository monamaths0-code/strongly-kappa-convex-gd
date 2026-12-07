"""Section 4.2 (a function that is nonconvex at every scale) and Example 5.5.

    Psi(xi) = |xi|^2 (1 + c sin(ln |xi|^2)),  Psi(0) = 0,  xi in R^2,  c = 1/2.

* Proposition 4.8: log-periodic homogeneity, gradient, Lipschitz constant, nonconvexity at every scale.
* Proposition 4.9: random tests of membership for (omega, varsigma) = (0.5, 0.15) and (0.75, 0.32)
  (the rigorous proof is in 08_interval_proof.py).
* Theorems 3.4, 3.6, 3.9 and Corollary 3.13 along gradient descent from five starts.

Output:  results/tables/table6_example5_gd.tex
         results/data/summary_section4.2.json, example5_runs.json   (used by 07_*.py)
Time:    about 10 minutes (40,012,930 checks).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # makes "skgd" importable without installing
from skgd.paths import TAB, DATA
import numpy as np, json, os
from scipy.integrate import quad
c = 0.5
Lam = 2 + c*np.sqrt(40)
PAIRS = [(0.5, 0.15), (0.75, 0.32)]
kap = lambda t, w: t + w*t*(1-t)

def Psi(X):
    X = np.atleast_2d(X); r2 = np.sum(X*X, 1); out = np.zeros_like(r2); m = r2 > 0
    out[m] = r2[m]*(1 + c*np.sin(np.log(r2[m]))); return out
def P1(x): return float(Psi(x)[0])
def Gr(x):
    r2 = x@x
    if r2 == 0: return np.zeros_like(x)
    u = np.log(r2); return 2*x*(1 + c*(np.sin(u) + np.cos(u)))

res = dict(c=c, Lambda=Lam)
# ---- basic facts
u = np.linspace(0, 2*np.pi, 200001)
rad2 = 2 + c*(6*np.cos(u) - 2*np.sin(u)); tan2 = 2*(1 + c*(np.sin(u) + np.cos(u)))
res["radial_second_derivative_range"] = [float(rad2.min()), float(rad2.max())]
res["tangential_eigen_range"] = [float(tan2.min()), float(tan2.max())]
res["no_other_stationary_point"] = bool(np.min(1 + c*(np.sin(u) + np.cos(u))) > 0)
assert rad2.min() < 0 and abs(rad2.max() - Lam) < 1e-6 and tan2.max() <= Lam and res["no_other_stationary_point"]
x = np.array([0.7, -1.3]); assert abs(P1(np.exp(np.pi)*x) - np.exp(2*np.pi)*P1(x)) < 1e-9*P1(np.exp(np.pi)*x)
# gradient check
for _ in range(5):
    x = np.random.default_rng(_).normal(size=2); h = 1e-6
    num = np.array([(P1(x+h*e) - P1(x-h*e))/(2*h) for e in np.eye(2)]); assert np.allclose(num, Gr(x), rtol=1e-6, atol=1e-8)
print("facts:", res)

# ---- membership on the compact set (random + structured samples)
rng = np.random.default_rng(1)
def sample(N):
    r = np.exp(rng.uniform(0, np.pi, N)); X = np.stack([r, np.zeros(N)], 1)
    rr = r*rng.uniform(0, 1, N)**np.where(rng.uniform(size=N) < 0.5, 0.5, 3.0); th = rng.uniform(0, 2*np.pi, N)
    th = np.where(rng.uniform(size=N) < 0.25, np.pi, th)                       # many segments through the origin
    Y = np.stack([rr*np.cos(th), rr*np.sin(th)], 1)
    t = rng.uniform(0, 1, N); t = np.where(rng.uniform(size=N) < 0.2, rng.choice([1e-4, 0.5, 1-1e-4], N), t)
    return X, Y, t
total = 0; worst = {f"{w},{s}": np.inf for w, s in PAIRS}; worst_w0 = -np.inf; inf_vs = {w: np.inf for w, _ in PAIRS}
for rep in range(40):
    X, Y, t = sample(500_000); Z = t[:, None]*X + (1-t[:, None])*Y
    PX, PY, PZ = Psi(X), Psi(Y), Psi(Z); d2 = np.sum((X-Y)**2, 1)
    for w, s in PAIRS:
        slack = kap(t, w)*PX + kap(1-t, w)*PY - s*t*(1-t)*d2 - PZ          # must be >= 0
        worst[f"{w},{s}"] = min(worst[f"{w},{s}"], float(np.min(slack/(t*(1-t)*d2))))
        inf_vs[w] = min(inf_vs[w], float(np.min((w*(PX+PY) - (PZ - t*PX - (1-t)*PY)/(t*(1-t)))/d2)))
    worst_w0 = max(worst_w0, float(np.max((PZ - t*PX - (1-t)*PY)/(t*(1-t)*d2))))
    total += len(t)
res["membership_checks"] = total*len(PAIRS); res["membership_min_slack_over_t(1-t)d2"] = worst
res["largest_admissible_varsigma"] = inf_vs; res["convexity_defect_max_over_t(1-t)d2"] = worst_w0
print("membership:", worst, "largest admissible varsigma:", inf_vs, "max convexity defect:", worst_w0)
assert all(v > 0 for v in worst.values()) and worst_w0 > 0

# ---- not of the form (4.1): the drops of the radial derivative grow linearly with r
r = np.exp(np.linspace(-6, 6, 400001)); dr = 2*r*(1 + c*(np.sin(np.log(r*r)) + np.cos(np.log(r*r))))
drops = []; k = 0
inc = np.diff(dr) < 0
starts = np.where(np.diff(inc.astype(int)) == 1)[0] + 1; ends = np.where(np.diff(inc.astype(int)) == -1)[0] + 1
for a in starts:
    b = ends[ends > a]
    if len(b): drops.append((r[a], dr[a] - dr[b[0]]))
drops = np.array(drops); res["radial_derivative_drop_over_r"] = [float(np.min(drops[:, 1]/drops[:, 0])), float(np.max(drops[:, 1]/drops[:, 0]))]
print("drop of Psi_r over each decreasing interval, divided by r:", res["radial_derivative_drop_over_r"])

# ---- gradient descent from five starts
starts = [(3.0, 2.0), (-40.0, 25.0), (0.02, -0.05), (500.0, -800.0), (-1.2, -0.3)]
K = 400; runs = []; cnt = dict(thm36=0, thm34=0, cert=0); viol = dict(thm36=0, thm34=0, cert=0)
for x0 in starts:
    x = np.array(x0); tr = [x.copy()]
    for _ in range(K): x = x - Gr(x)/Lam; tr.append(x.copy())
    tr = np.array(tr); gap = Psi(tr); g2 = np.array([Gr(v)@Gr(v) for v in tr]); ks = np.arange(K+1)
    good = gap > 1e-300
    for w, s in PAIRS:
        rho = 1 - 2*s*(1-w)/Lam
        cnt["thm36"] += K+1; viol["thm36"] += int(np.sum(gap > rho**ks*gap[0]*(1+1e-12)))
        cnt["thm34"] += K+1; viol["thm34"] += int(np.sum(g2 < 4*s*(1-w)*gap*(1-1e-12)))
        C = (2*w)*gap/(1+w) + g2/(4*s*(1+w))
        cnt["cert"] += K+1; viol["cert"] += int(np.sum(C < gap*(1-1e-12)))
    rat = gap[1:][good[1:] & good[:-1]]/gap[:-1][good[1:] & good[:-1]]
    runs.append(dict(x0=x0, gap0=float(gap[0]), gapK=float(gap[-1]), max_ratio=float(np.max(rat)), mean_ratio=float(np.exp(np.mean(np.log(rat)))),
                     gap=gap.tolist(), traj=tr.tolist()))
    print(f"start {x0}: gap0={gap[0]:.4e} gap{K}={gap[-1]:.3e}  worst one-step ratio={np.max(rat):.4f}  mean ratio={runs[-1]['mean_ratio']:.4f}")
res["rho"] = {f"{w},{s}": 1 - 2*s*(1-w)/Lam for w, s in PAIRS}
res["gd_checks"] = cnt; res["gd_violations"] = viol
assert all(v == 0 for v in viol.values())

# ---- Theorem 3.9 along gradient steps
def frac_mid(phi, nu):
    val, _ = quad(lambda t: phi(t)+phi(1-t), 0, 1, weight='alg', wvar=(nu-1, 0), limit=400, epsabs=0, epsrel=1e-12)
    return nu/2*val
Knu = lambda w, nu: 1 + 2*w*nu/((nu+1)*(nu+2))
t3 = v3 = 0; hh_rows = []
for run in runs[:3]:
    tr = np.array(run["traj"])
    for k in range(30):
        a, b = tr[k], tr[k+1]; dl = b-a; d2 = dl@dl; phi = lambda t: P1(a + t*dl)
        for nu in [0.25, 0.5, 1.0, 2.0, 3.0]:
            M = frac_mid(phi, nu)
            for w, s in PAIRS:
                h = kap(.5, w)
                L = phi(.5)/(2*h) + s*d2*(nu**2-nu+2)/(8*h*(nu+1)*(nu+2))
                R = Knu(w, nu)*(phi(0)+phi(1))/2 - s*nu*d2/((nu+1)*(nu+2))
                t3 += 1; v3 += not (L <= M*(1+1e-10) and M <= R*(1+1e-10))
                if run is runs[0] and k in (0, 5, 20) and nu in (0.5, 1.0, 3.0) and w == 0.5:
                    hh_rows.append((k, nu, L, M, R))
res["hh_checks"] = (t3, int(v3)); assert v3 == 0
print("Theorem 3.9 checks:", t3, "violations", v3)
res["total_checks"] = int(res["membership_checks"] + sum(cnt.values()) + t3)
print("total checks", res["total_checks"])
json.dump({k: v for k, v in res.items()}, open(DATA / "summary_section4.2.json", "w"), indent=1, default=float)
json.dump(dict(runs=[{k: v for k, v in r.items()} for r in runs], hh_rows=hh_rows), open(DATA / "example5_runs.json", "w"), default=float)

# Table 6: gradient descent from five starts; last column = bound of Theorem 3.6 at k = 100, (omega, varsigma) = (0.5, 0.15)
def sci(v):
    if v == 0: return "$0$"
    e = int(np.floor(np.log10(abs(v)))); return f"${v:.4f}$" if -2 <= e <= 3 else f"${v/10**e:.3f}\\times10^{{{e}}}$"
rho6 = 1 - 2*0.15*(1 - 0.5)/Lam; rows = []
for r in runs:
    rows.append(f"$({r['x0'][0]:g},\\,{r['x0'][1]:g})$ & {sci(r['gap0'])} & {sci(r['gap'][100])} & ${r['max_ratio']:.4f}$ & {sci(rho6**100*r['gap0'])} \\\\")
open(TAB / "table6_example5_gd.tex", "w").write("\n".join(rows))
print("Table 6 written")
