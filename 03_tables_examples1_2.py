"""Tables 2, A1, A2 and A3 (Examples 5.1 and 5.2), and the random checks of Section 3.

Checks Definition 2.1, Lemma 3.1, Theorems 3.4, 3.6, 3.9 and Corollary 3.11 at random points and
along the gradient steps of both examples, and counts every check.

Output:  results/tables/table2_*.tex, tableA1_*.tex, tableA2_*.tex, tableA3_*.tex, supplementary_checks_sections3_5.tex
         results/data/summary_sections3_5.json
Time:    about 2 minutes.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # makes "skgd" importable without installing
from skgd.paths import TAB, DATA
import numpy as np, os, json
from scipy.integrate import quad
from scipy.optimize import minimize

rng = np.random.default_rng(2026)
kap = lambda t, w: t + w*t*(1-t)
Th = lambda w: 1 + w
Up = lambda w: 1 - w
OM = [0.0, 0.25, 0.5]

def sci(v, d=3):
    if v == 0: return "$0$"
    e = int(np.floor(np.log10(abs(v)))); m = v/10**e
    if -2 <= e <= 2: return f"${v:.{max(d+1-e-1,0) if e>=0 else d+1}f}$" if False else f"${v:.4f}$"
    return f"${m:.{d}f}\\times10^{{{e}}}$"
def fx(v, d=4): return f"${v:.{d}f}$"

def frac_mid(phi, nu):
    val, _ = quad(lambda t: phi(t)+phi(1-t), 0, 1, weight='alg', wvar=(nu-1, 0), limit=200, epsabs=1e-13, epsrel=1e-13)
    return nu/2*val
K_nu = lambda w, nu: 1 + 2*w*nu/((nu+1)*(nu+2))
def thm3(P, a, b, w, vs, nu):
    d = b-a; d2 = d@d; phi = lambda t: P(a+t*d); h = kap(.5, w)
    L = P((a+b)/2)/(2*h) + vs*d2*(nu**2-nu+2)/(8*h*(nu+1)*(nu+2))
    R0 = K_nu(w, nu)*(P(a)+P(b))/2
    return L, frac_mid(phi, nu), R0 - vs*nu*d2/((nu+1)*(nu+2)), R0
def bound(e0, k, w, vs, Lam, Ps):
    rho = 1-2*vs*Up(w)/Lam
    return rho**k*e0 + (1-rho**k)*(Th(w)-Up(w))*Ps/Up(w)

counts = {}
def gd(G, x0, Lam, K):
    xs = [x0.copy()]
    for _ in range(K): xs.append(xs[-1]-G(xs[-1])/Lam)
    return np.array(xs)

def random_checks(name, P, G, vs, Ps, n=20000):
    viol = {"def": 0, "lemma": 0, "thm1": 0}; tot = 0
    for _ in range(n):
        x = rng.normal(size=2)*4; y = rng.normal(size=2)*4; t = rng.uniform()
        for w in OM:
            tot += 1
            viol["def"] += P(t*x+(1-t)*y) > kap(t, w)*P(x)+kap(1-t, w)*P(y)-vs*t*(1-t)*np.sum((x-y)**2)+1e-10
            viol["lemma"] += Th(w)*P(y) < Up(w)*P(x)+G(x)@(y-x)+vs*np.sum((y-x)**2)-1e-10
            viol["thm1"] += G(x)@G(x) < 4*vs*(Up(w)*P(x)-Th(w)*Ps)-1e-10
    counts[name] = dict(total=tot, **{k: int(v) for k, v in viol.items()})

def thm3_rows(P, traj, vs, ks, nus=(0.5, 1.0, 3.0), oms=(0.0, 0.25)):
    s = []
    for k in ks:
        for nu in nus:
            for w in oms:
                L, M, R, R0 = thm3(P, traj[k], traj[k+1], w, vs, nu)
                s.append(f"{k} & {nu:g} & {w:g} & {fx(L)} & {fx(M)} & {fx(R)} & {fx(R0)} \\\\")
    return "\n".join(s)

def thm3_all(name, P, traj, vs, K):
    v = 0; t = 0; mingap = np.inf
    for k in range(K):
        for nu in [0.25, 0.5, 1, 1.5, 2, 3]:
            for w in OM:
                L, M, R, _ = thm3(P, traj[k], traj[k+1], w, vs, nu); t += 1
                v += not (L <= M+1e-11 and M <= R+1e-11)
    counts[name+"_thm3"] = dict(total=t, viol=int(v))

# ===================== Example 1 =====================
Q = np.array([[5., 2.], [2., 2.]]); xs_ = np.array([1., -1.]); vs1, Lam1 = 0.5, 6.0
def ex1(Ps): return (lambda x: 0.5*(x-xs_)@Q@(x-xs_)+Ps), (lambda x: Q@(x-xs_))
P1a, G1 = ex1(1.0); P1b, _ = ex1(0.0)
tr1 = gd(G1, np.array([4., 3.]), Lam1, 40)
e1 = np.array([P1a(x) for x in tr1]) - 1.0
random_checks("ex1_Ps1", P1a, G1, vs1, 1.0); random_checks("ex1_Ps0", P1b, G1, vs1, 0.0)
rows = []
for k in [0, 1, 2, 5, 10, 20, 40]:
    c = [sci(e1[k]), sci(bound(e1[0], k, 0, vs1, Lam1, 1))]
    c += [sci(bound(e1[0], k, w, vs1, Lam1, 1.0)) for w in (0.25, 0.5)]
    c += [sci(bound(e1[0], k, w, vs1, Lam1, 0.0)) for w in (0.25, 0.5)]
    rows.append(f"{k} & " + " & ".join(c) + " \\\\")
open(TAB / "tableA1_example1_theorem3.6.tex", "w").write("\n".join(rows))
open(TAB / "tableA2_example1_theorem3.9.tex", "w").write(thm3_rows(P1a, tr1, vs1, [0, 5]))
thm3_all("ex1", P1a, tr1, vs1, 40)

# ===================== Example 2 =====================
lc = lambda x: np.logaddexp(x, -x)-np.log(2)
P2 = lambda x: float(np.sum(lc(np.asarray(x))) + 0.5*x[0]**2 + 2*x[1]**2 + 1)
G2 = lambda x: np.tanh(x) + np.array([1., 4.])*x
vs2, Lam2 = 0.5, 5.0
tr2 = gd(G2, np.array([3., -2.]), Lam2, 30)
e2 = np.array([P2(x) for x in tr2]) - 1.0
random_checks("ex2", P2, G2, vs2, 1.0)
rows = []
for k in [0, 1, 2, 5, 10, 15, 20, 30]:
    rows.append(f"{k} & {sci(tr2[k,0])} & {sci(tr2[k,1])} & {sci(e2[k])} & " +
                " & ".join(sci(bound(e2[0], k, w, vs2, Lam2, 1.0)) for w in OM) + " \\\\")
open(TAB / "table2_example2_theorem3.6.tex", "w").write("\n".join(rows))
open(TAB / "tableA3_example2_theorem3.9.tex", "w").write(thm3_rows(P2, tr2, vs2, [0, 5]))
thm3_all("ex2", P2, tr2, vs2, 30)
ratio2 = e2[1:]/e2[:-1]

# ---- Corollary (fractional mean along trajectory) check, both examples
def cor_check(P, traj, e, vs, Lam, Ps, K):
    v = 0; t = 0
    for k in range(K):
        g = (traj[k]-traj[k+1])*Lam
        for nu in [0.5, 1, 3]:
            for w in OM:
                _, M, _, _ = thm3(P, traj[k], traj[k+1], w, vs, nu)
                rhs = K_nu(w, nu)*(Ps + bound(e[0], k, w, vs, Lam, Ps)) - vs*nu*(g@g)/(Lam**2*(nu+1)*(nu+2))
                v += M > rhs + 1e-11; t += 1
    return t, v
counts["cor_ex1"] = dict(zip(["total", "viol"], map(int, cor_check(P1a, tr1, e1, vs1, Lam1, 1.0, 40))))
counts["cor_ex2"] = dict(zip(["total", "viol"], map(int, cor_check(P2, tr2, e2, vs2, Lam2, 1.0, 30))))

# ---- nu=1 vs nu=2 identity
phi = lambda t: np.exp(3*t)+np.sin(5*t)
nu_id = (frac_mid(phi, 1), frac_mid(phi, 2))

summary = dict(counts=counts, ex1_rho=[1-2*vs1*Up(w)/Lam1 for w in OM], ex2_rho=[1-2*vs2*Up(w)/Lam2 for w in OM],
               ex1_e0=e1[0], ex1_e40=e1[40], ex2_e0=e2[0], ex2_e30=e2[30], ex2_ratio_tail=ratio2[-5:].tolist(),
               ex1_ratio_tail=(e1[1:]/e1[:-1])[-5:].tolist(),
               nu_identity=nu_id)
print(json.dumps(summary, indent=1, default=float))
json.dump(summary, open(DATA / "summary_sections3_5.json", "w"), indent=1, default=float)

# ---- Theorem 2 (GD bound) counts for the two examples
c2 = {}
for nm, e, vs, Lam, Pss in [("ex1_Ps1", e1, vs1, Lam1, 1.0), ("ex1_Ps0", e1, vs1, Lam1, 0.0), ("ex2", e2, vs2, Lam2, 1.0)]:
    ks = np.arange(len(e)); v = 0
    for w_ in OM: v += int(np.sum(e > bound(e[0], ks, w_, vs, Lam, Pss) + 1e-10))
    c2[nm] = (len(e)*3, v)
C = counts
R = []
def row(res, case, tot, v): R.append(f"{res} & {case} & {tot:,} & {v} \\\\".replace(",", "{,}"))
for res, key in [("Definition~\\ref{def:shc}", "def"), ("Lemma~\\ref{lem:grad}", "lemma"), ("Theorem~\\ref{thm:pl}", "thm1")]:
    row(res, "Example~\\ref{ex:quad}, $\\Psi_{\\star}=1$", C["ex1_Ps1"]["total"], C["ex1_Ps1"][key])
    row(res, "Example~\\ref{ex:quad}, $\\Psi_{\\star}=0$", C["ex1_Ps0"]["total"], C["ex1_Ps0"][key])
    row(res, "Example~\\ref{ex:nonquad}", C["ex2"]["total"], C["ex2"][key])
row("Theorem~\\ref{thm:gd}", "Example~\\ref{ex:quad}, $\\Psi_{\\star}=1$", *c2["ex1_Ps1"])
row("Theorem~\\ref{thm:gd}", "Example~\\ref{ex:quad}, $\\Psi_{\\star}=0$", *c2["ex1_Ps0"])
row("Theorem~\\ref{thm:gd}", "Example~\\ref{ex:nonquad}", *c2["ex2"])
row("Theorem~\\ref{thm:hh}", "Example~\\ref{ex:quad}", C["ex1_thm3"]["total"], C["ex1_thm3"]["viol"])
row("Theorem~\\ref{thm:hh}", "Example~\\ref{ex:nonquad}", C["ex2_thm3"]["total"], C["ex2_thm3"]["viol"])
row("Corollary~\\ref{cor:traj}", "Example~\\ref{ex:quad}", C["cor_ex1"]["total"], C["cor_ex1"]["viol"])
row("Corollary~\\ref{cor:traj}", "Example~\\ref{ex:nonquad}", C["cor_ex2"]["total"], C["cor_ex2"]["viol"])
open(TAB / "supplementary_checks_sections3_5.tex", "w").write("\n".join(R))
tot = sum(int(r.split("&")[2].replace("{,}", "")) for r in R)
viol_tot = sum(int(r.split("&")[3].replace("\\\\", "")) for r in R)
print("TOTAL CHECKS", tot, "TOTAL VIOLATIONS", viol_tot)
