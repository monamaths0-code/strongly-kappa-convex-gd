"""Section 6.4: the fractional Hermite-Hadamard inequality (Theorem 3.9) as a test of the assumed constant.
Run after 10_ml_noisy_data.py.

For both experiments of Sections 6.1 and 6.2 we pretend that the constant is f * varsigma, with
f in {1, 1.5, 2, 4, 10} (f = 1 is the true constant), and
  * test, along every gradient step, whether the fractional mean (nu = 1, omega = 0) stays between the
    two sides of (3.9); the mean is computed with 8-point Gauss-Legendre quadrature;
  * stop training with the a posteriori bound (3.10) computed with the assumed constant;
  * use an adaptive rule: whenever the test fails, halve the assumed constant and test the step again.

Output:  results/tables/table11_constant_test.tex
         results/data/summary_constant_test.json
Time:    about 1 minute.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # makes "skgd" importable without installing
from skgd.paths import TAB, DATA
import numpy as np, json
from numpy.polynomial import legendre as Lg
D = np.load(DATA / "ml_noisy_data.npz"); S = json.load(open(DATA / "summary_ml_noisy.json"))
T, U, Y = D["T"], D["U"], D["Y"]; Phi = Lg.legvander(2*(T/5)**0.7 - 1, 8); m = len(T)
gx, gw = np.polynomial.legendre.leggauss(8); gx = (gx + 1)/2; gw = gw/2
FACT = [1, 1.5, 2, 4, 10]; EPS = [1e-3, 1e-6, 1e-9]

def experiments():
    G = Phi.T@Phi/m; g0 = Phi.T@U/m; ev = np.linalg.eigvalsh(G); xs = np.linalg.solve(G, g0)
    P = lambda x: 0.5*np.mean((Phi@x - U)**2); Gr = lambda x: G@x - g0
    yield "sec:mlclean", P, Gr, ev[-1], ev[0]/2, P(xs), 600
    dl, vp = S["delta"], S["varpi"]
    hub = lambda r: np.where(np.abs(r) <= dl, 0.5*r*r, dl*(np.abs(r) - 0.5*dl))
    P2 = lambda x: float(np.mean(hub(Phi@x - Y)) + 0.5*vp*x@x)
    G2 = lambda x: Phi.T@np.clip(Phi@x - Y, -dl, dl)/m + vp*x
    yield "sec:mlnoisy", P2, G2, S["Lambda"], S["varsigma"], S["Psistar"], 6000

def hh_ok(P, a, b, vs):
    d = b - a; d2 = d@d; phi = lambda t: P(a + t*d)
    p0, p1, ph = phi(0), phi(1), phi(0.5); mean = sum(w*phi(t) for t, w in zip(gx, gw))
    tol = 1e-11*max(p0, p1)
    return (ph + vs*d2/12 <= mean + tol) and (mean <= (p0 + p1)/2 - vs*d2/6 + tol)

res = []; nchecks = 0
for name, P, Gr, Lam, vs0, Ps, K in experiments():
    x = np.zeros(9); tr = [x.copy()]
    for _ in range(K): x = x - Gr(x)/Lam; tr.append(x.copy())
    tr = np.array(tr); gap = np.array([P(v) for v in tr]) - Ps; g2 = np.array([Gr(v)@Gr(v) for v in tr])
    live = gap > 1e-13                                   # below this the gap is at the level of rounding errors
    for f in FACT:
        vs = f*vs0
        flag = next((k for k in range(K) if live[k] and not hh_ok(P, tr[k], tr[k+1], vs)), None)
        C = g2/(4*vs); stop = {e: int(np.argmax(C <= e)) for e in EPS}
        va = vs; astop = {}
        for k in range(K+1):
            if k < K and live[k]:
                n = 0
                while not hh_ok(P, tr[k], tr[k+1], va) and n < 60: va /= 2; n += 1
                nchecks += n + 1
            ck = g2[k]/(4*va)
            for e in EPS:
                if e not in astop and ck <= e: astop[e] = dict(k=k, safe=bool(gap[k] <= e), vs_ratio=va/vs0)
        res.append(dict(exp=name, f=f, flag=flag,
                        stop={str(e): dict(k=stop[e], gap=float(gap[stop[e]]), wrong=bool(gap[stop[e]] > e)) for e in EPS},
                        adaptive={str(e): astop[e] for e in EPS}))
        print(name, f, "flag", flag, {e: (stop[e], f"{gap[stop[e]]:.2e}") for e in EPS}, {e: (astop[e]["k"], astop[e]["safe"]) for e in EPS})
assert all(r["flag"] is None for r in res if r["f"] == 1)
assert all(a["safe"] for r in res for a in r["adaptive"].values())
json.dump(dict(results=res, checks=nchecks), open(DATA / "summary_constant_test.json", "w"), indent=1, default=float)

def sci(v):
    e = int(np.floor(np.log10(v))); return f"${v/10**e:.1f}\\times10^{{{e}}}$"
rows = []
for r in res:
    s, a = r["stop"]["1e-06"], r["adaptive"]["1e-06"]
    rows.append(f"Section~\\ref{{{r['exp']}}} & ${r['f']:g}$ & {'--' if r['flag'] is None else r['flag']} & {s['k']} & {sci(s['gap'])} & {'yes' if s['wrong'] else 'no'} & {a['k']} \\\\")
open(TAB / "table11_constant_test.tex", "w").write("\n".join(rows))
print("tests:", nchecks)
