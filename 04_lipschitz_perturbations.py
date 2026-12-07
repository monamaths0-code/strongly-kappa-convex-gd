"""Section 4.1 (strongly convex function plus a Lipschitz perturbation), Examples 5.3 and 5.4.

* Lemma 4.1 on three Lipschitz functions (6,000,000 random tests).
* Theorem 4.2: membership of the shifted Rastrigin-type function
      Psi(xi) = |xi|^2 + A sum_i (1 - cos 2 pi xi_i),  A = 0.1,  n = 2   (nonconvex).
* Corollary 4.4: gradient descent from five starts and the bound over a grid of (omega, varsigma).
* Corollary 4.6: Theorem 3.9 along the steps of the shifted function.
* Proposition 4.5: the family that shows the factor-four sharpness.

Output:  results/tables/table3_example3_membership.tex, table4_example3_gd.tex,
         table5_example4_sharpness.tex, supplementary_example3_theorem3.9.tex
         results/data/summary_section4.1.json, example3_runs.npy   (used by 05_*.py)
Time:    about 5 minutes.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # makes "skgd" importable without installing
from skgd.paths import TAB, DATA
import numpy as np, json, os
from scipy.integrate import quad
rng = np.random.default_rng(7)
kap = lambda t, w: t + w*t*(1-t); Th = lambda w: 1+w; Up = lambda w: 1-w
res = {}

# ---------------- Lemma 4.1 on several Lipschitz g
tests = {"3cos(x)": (lambda x: 3*np.cos(x), 3.0),
         "0.1(1-cos 2pi x)": (lambda x: 0.1*(1-np.cos(2*np.pi*x)), 0.2*np.pi),
         "ln(1+x^2)": (lambda x: np.log1p(x*x), 1.0)}
worstA = {}
for nm, (g, L) in tests.items():
    x = rng.uniform(-20, 20, 2_000_000); y = x + rng.normal(0, rng.choice([0.01, 0.3, 3, 15], x.size)); t = rng.uniform(0, 1, x.size)
    G = t*g(x) + (1-t)*g(y) - g(t*x+(1-t)*y)
    worstA[nm] = float(np.min(G + 2*L*t*(1-t)*np.abs(x-y)))
    assert worstA[nm] >= -1e-10, nm
res["lemma4.1_min_slack"] = worstA; print("Lemma 4.1 min slack:", worstA)

# ---------------- Rastrigin-type example (n = 2)
A = 0.1; n = 2; s = 1.0                          # Phi = |x|^2 has chord gap exactly t(1-t)d^2 -> s = 1
Lg = 2*np.pi*A*np.sqrt(n)                         # |grad g| <= 2 pi A sqrt(n)
Lam = 2 + 4*np.pi**2*A                            # Hessian diag 2 + 4pi^2 A cos(.) in [2-3.95, 2+3.95]
P  = lambda x: float(np.sum(x*x) + A*np.sum(1 - np.cos(2*np.pi*x)))
Gr = lambda x: 2*x + 2*np.pi*A*np.sin(2*np.pi*x)
Ps = 0.0
print(f"Rastrigin-type: L_g={Lg:.4f}, Lambda={Lam:.4f}, min Hessian={2-4*np.pi**2*A:.4f} (<0 -> nonconvex)")
res["rastrigin"] = dict(A=A, n=n, s=s, Lg=Lg, Lam=Lam, minHess=2-4*np.pi**2*A)

# Theorem 4.2 membership check for the shifted function, several (w, c)
pairs = [(0.25, 0.25), (0.5, 0.5), (0.5, 0.25), (0.75, 0.25)]
memb = {}
N = 400_000
X = rng.normal(size=(N, n))*rng.choice([0.2, 1, 3], (N, 1)); Y = X + rng.normal(size=(N, n))*rng.choice([0.05, 0.5, 2, 6], (N, 1)); T = rng.uniform(0, 1, N)
PX = np.sum(X*X, 1) + A*np.sum(1-np.cos(2*np.pi*X), 1); PY = np.sum(Y*Y, 1) + A*np.sum(1-np.cos(2*np.pi*Y), 1)
Z = T[:, None]*X + (1-T[:, None])*Y; PZ = np.sum(Z*Z, 1) + A*np.sum(1-np.cos(2*np.pi*Z), 1); D2 = np.sum((X-Y)**2, 1)
for w, c in pairs:
    m0 = Lg**2/(2*w*(s-c))
    lhs = PZ + m0; rhs = kap(T, w)*(PX+m0) + kap(1-T, w)*(PY+m0) - c*T*(1-T)*D2
    memb[f"w={w},c={c}"] = dict(m0=m0, max_violation=float(np.max(lhs-rhs)), bias=Lg**2/((1-w)*(s-c)), rho=1-2*c*(1-w)/Lam)
    assert np.max(lhs-rhs) <= 1e-9
# and WITHOUT the shift (m = 0) the definition fails for w>0 small c? (shows the shift is needed)
lhs = PZ; rhs = kap(T, 0.5)*PX + kap(1-T, 0.5)*PY - 0.25*T*(1-T)*D2
memb["no_shift_w=0.5,c=0.25_max_violation"] = float(np.max(lhs-rhs))
res["membership"] = memb; print(json.dumps(memb, indent=1))

# Corollary 4.4: GD from several starts, envelope bound over a (w,c) grid
W = np.linspace(0.02, 0.98, 49); C = np.linspace(0.02, 0.98, 49)*s
def envelope(e0, k):
    best = np.inf
    for w in W:
        for c in C:
            rho = 1 - 2*c*(1-w)/Lam; b = Lg**2/((1-w)*(s-c))
            best = min(best, rho**k*e0 + (1-rho**k)*b)
    return best
starts = [np.array(v, float) for v in [(3.0, 2.5), (-2.2, 2.8), (0.45, -0.45), (1.6, -3.1), (-3.4, -1.2)]]
K = 60; runs = []; viol = 0; cnt = 0
for x0 in starts:
    x = x0.copy(); traj = [x.copy()]
    for _ in range(K): x = x - Gr(x)/Lam; traj.append(x.copy())
    traj = np.array(traj); gap = np.array([P(v) for v in traj]) - Ps
    env = np.array([envelope(gap[0], k) for k in range(K+1)])
    fixed = {}
    for w, c in pairs:
        rho = 1-2*c*(1-w)/Lam; b = Lg**2/((1-w)*(s-c)); bd = rho**np.arange(K+1)*gap[0] + (1-rho**np.arange(K+1))*b
        viol += int(np.sum(gap > bd + 1e-12)); cnt += K+1; fixed[f"{w},{c}"] = bd
    viol += int(np.sum(gap > env + 1e-12)); cnt += K+1
    runs.append(dict(x0=x0.tolist(), xK=traj[-1].tolist(), gap0=gap[0], gapK=gap[-1], env_final=env[-1], gap=gap.tolist(), env=env.tolist(), traj=traj.tolist()))
print("Corollary 4.4: violations", viol, "of", cnt)
for r in runs: print(f"  x0={r['x0']}: gap0={r['gap0']:.4f} -> gapK={r['gapK']:.3e}, xK={np.round(r['xK'],4)}, envelope at K={r['env_final']:.4f}")
res["gd_runs"] = [{k: v for k, v in r.items() if k not in ("gap", "env", "traj")} for r in runs]; res["gd_checks"] = (cnt, viol)
inf_bias = Lg**2/s; res["bias_infimum"] = inf_bias

# Theorem 3.9 (fractional HH) on the SHIFTED nonconvex function along GD steps
def fmean(phi, nu):
    v, _ = quad(lambda t: phi(t)+phi(1-t), 0, 1, weight='alg', wvar=(nu-1, 0), limit=200, epsabs=0, epsrel=1e-12); return nu/2*v
Knu = lambda w, nu: 1 + 2*w*nu/((nu+1)*(nu+2))
v3 = t3 = 0; hh_rows = []
for r in runs[:3]:
    traj = np.array(r["traj"])
    for k in range(20):
        a, b = traj[k], traj[k+1]; d = b-a; d2 = d@d
        for (w, c) in pairs:
            m0 = Lg**2/(2*w*(s-c)); Pss = lambda z: P(z) + m0
            phi = lambda tt: Pss(a+tt*d)
            for nu in [0.5, 1.0, 3.0]:
                M = fmean(phi, nu); h = kap(.5, w)
                Lb = Pss((a+b)/2)/(2*h) + c*d2*(nu*nu-nu+2)/(8*h*(nu+1)*(nu+2))
                Rb = Knu(w, nu)*(Pss(a)+Pss(b))/2 - c*nu*d2/((nu+1)*(nu+2))
                t3 += 1; v3 += not (Lb <= M + 1e-10 and M <= Rb + 1e-10)
                if r is runs[0] and k in (0, 5) and (w, c) == (0.5, 0.25): hh_rows.append((k, nu, Lb, M, Rb))
print("Theorem 3.9 on shifted nonconvex function:", v3, "violations of", t3)
res["hh_checks"] = (t3, v3)

# ---------------- Proposition 4.5: sharpness family  Psi_j(x) = s x^2 + L l_j cos(x/l_j)
Ls, ss = 1.0, 1.0; sharp = []
for j in [1, 2, 5, 10, 50, 200]:
    l = Ls/(2*ss*(2*np.pi*j + np.pi/2)); xc = Ls/(2*ss)
    f = lambda x: ss*x*x + Ls*l*np.cos(x/l); df = lambda x: 2*ss*x - Ls*np.sin(x/l)
    grid = np.linspace(-2, 2, 400001); fstar = np.min(f(grid))
    Lam_j = 2*ss + Ls/l; xn = xc - df(xc)/Lam_j
    sharp.append(dict(j=j, ell=l, grad_at_xc=float(df(xc)), gd_moves=float(abs(xn-xc)), gap_at_xc=float(f(xc)-fstar), lower=Ls**2/(4*ss), ours=Ls**2/ss))
    assert abs(df(xc)) < 1e-9
print("Proposition 4.5:"); [print("  ", d) for d in sharp]
res["sharpness"] = sharp

# ---------------- tables
def sci(v):
    if v == 0: return "$0$"
    e = int(np.floor(np.log10(abs(v)))); return f"${v:.4f}$" if -2 <= e <= 2 else f"${v/10**e:.3f}\\times10^{{{e}}}$"
rows = []
for r in runs:
    xk = np.array(r["xK"]); kind = "global" if np.linalg.norm(xk) < 1e-6 else "local"
    rows.append(f"$({r['x0'][0]:g},\\,{r['x0'][1]:g})$ & {sci(r['gap0'])} & {sci(r['gapK'])} & $({xk[0]:.4f},\\,{xk[1]:.4f})$ & {sci(r['env_final'])} \\\\")
open(TAB / "table4_example3_gd.tex", "w").write("\n".join(rows))
rows = [f"{d['j']} & {sci(d['ell'])} & {d['gap_at_xc']:.4f} & {d['lower']:.4f} & {d['ours']:.4f} \\\\" for d in sharp]
open(TAB / "table5_example4_sharpness.tex", "w").write("\n".join(rows))
rows = [f"{k} & {nu:g} & {sci(Lb)} & {sci(M)} & {sci(Rb)} \\\\" for k, nu, Lb, M, Rb in hh_rows]
open(TAB / "supplementary_example3_theorem3.9.tex", "w").write("\n".join(rows))
json.dump(res, open(DATA / "summary_section4.1.json", "w"), indent=1, default=float)
np.save(DATA / "example3_runs.npy", np.array([dict(gap=r["gap"], env=r["env"], traj=r["traj"], x0=r["x0"]) for r in runs], dtype=object), allow_pickle=True)
# Table 3: membership of the shifted function (Theorem 4.2)
def sci2(v):
    e = int(np.floor(np.log10(abs(v)))); return f"${v/10**e:.2f}\\times10^{{{e}}}$"
rows = []
for w, c in sorted(pairs):
    d = memb[f"w={w},c={c}"]
    rows.append(f"${w:g}$ & ${c:g}$ & ${d['m0']:.4f}$ & ${d['rho']:.4f}$ & ${d['bias']:.4f}$ & {sci2(d['max_violation'])} \\\\")
open(TAB / "table3_example3_membership.tex", "w").write("\n".join(rows))
print("done")
