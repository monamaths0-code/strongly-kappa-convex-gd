"""Mean-value (centred) interval form for the interior boxes, with forward-mode interval differentiation."""
import numpy as np
from . import interval as ip
W, add, sub, mul, smul, sqr, log_pos, sin_i, cos_i = ip.W, ip.add, ip.sub, ip.mul, ip.smul, ip.sqr, ip.log_pos, ip.sin_i, ip.cos_i
c = ip.c
Z = lambda like: (np.zeros_like(like), np.zeros_like(like))
class Du:
    def __init__(s, v, g): s.v, s.g = v, g
def dadd(A, B): return Du(add(A.v, B.v), [add(x, y) for x, y in zip(A.g, B.g)])
def dsub(A, B): return Du(sub(A.v, B.v), [sub(x, y) for x, y in zip(A.g, B.g)])
def dmul(A, B): return Du(mul(A.v, B.v), [add(mul(A.v, y), mul(B.v, x)) for x, y in zip(A.g, B.g)])
def dsmul(s, A): return Du(smul(s, A.v), [smul(s, x) for x in A.g])
def dsqr(A): return Du(sqr(A.v), [smul(2.0, mul(A.v, x)) for x in A.g])
def dcos(A):
    ms = smul(-1.0, sin_i(A.v)); return Du(cos_i(A.v), [mul(ms, x) for x in A.g])
def dPsi(R):
    u = log_pos(R.v); h = add((np.ones_like(u[0]), np.ones_like(u[0])), smul(c, sin_i(u)))
    dh = add((np.ones_like(u[0]), np.ones_like(u[0])), smul(c, add(sin_i(u), cos_i(u))))
    return Du(mul(R.v, h), [mul(dh, x) for x in R.g])
def dconst(v, like): return Du((np.full_like(like, v), np.full_like(like, v)), [Z(like) for _ in range(4)])
def var(lo, hi, k):
    g = [Z(lo) for _ in range(4)]; g[k] = (np.ones_like(lo), np.ones_like(lo)); return Du((lo, hi), g)

def G_dual(r0, r1, q0, q1, a0, a1, t0, t1, omega, vs):
    r = var(r0, r1, 0); q = var(q0, q1, 1); a = var(a0, a1, 2); t = var(t0, t1, 3)
    one = dconst(1.0, r0)
    ca = dcos(a); sa = Du(sin_i(a.v), [mul(cos_i(a.v), x) for x in a.g])
    rq = dmul(r, q); y1 = dmul(rq, ca); y2 = dmul(rq, sa)
    Px = dPsi(dsqr(r)); Py = dPsi(dsqr(rq))
    omt = dsub(one, t)
    z1 = dadd(dmul(t, r), dmul(omt, y1)); z2 = dmul(omt, y2)
    Pz = dPsi(dadd(dsqr(z1), dsqr(z2)))
    D = dsub(dsub(Pz, dmul(t, Px)), dmul(omt, Py))
    p = dmul(t, omt)
    pv = p.v; pv = (np.maximum(pv[0], 1e-300), pv[1]); inv = W(1/pv[1], 1/pv[0]); inv2 = mul(inv, inv)
    Q = Du(mul(D.v, inv), [mul(sub(mul(x, pv), mul(D.v, y)), inv2) for x, y in zip(D.g, p.g)])
    d2 = dmul(dsqr(r), dsub(dadd(one, dsqr(q)), dsmul(2.0, dmul(q, ca))))
    return dsub(dsub(dsmul(omega, dadd(Px, Py)), dsmul(vs, d2)), Q)

def G_lower_mv(B, omega, vs):
    r0, r1, q0, q1, t0, t1, a0, a1 = B
    rc, qc, tc, ac = (r0+r1)/2, (q0+q1)/2, (t0+t1)/2, (a0+a1)/2
    Gc = G_dual(rc, rc, qc, qc, ac, ac, tc, tc, omega, vs).v[0]
    Gb = G_dual(r0, r1, q0, q1, a0, a1, t0, t1, omega, vs)
    h = [(r1-r0)/2, (q1-q0)/2, (a1-a0)/2, (t1-t0)/2]
    spread = sum(hh*np.maximum(np.abs(g[0]), np.abs(g[1])) for hh, g in zip(h, Gb.g))
    spread = spread*(1+1e-12) + 1e-300
    return np.maximum(Gc - spread, Gb.v[0])
