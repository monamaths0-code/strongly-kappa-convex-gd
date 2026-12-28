"""
Interval arithmetic and branch-and-bound for the computer-assisted proof of Proposition 4.9 by interval arithmetic and branch-and-bound.

Claim: for c = 1/2 and (omega, varsigma) in {(0.5, 0.15), (0.75, 0.32)},
    F = kappa(t) Psi(x) + kappa(1-t) Psi(y) - varsigma t(1-t)|x-y|^2 - Psi(t x + (1-t) y) >= 0
for all x, y in R^2 and t in [0,1], where kappa(t) = t + omega t(1-t) and Psi(xi) = |xi|^2 (1 + c sin ln|xi|^2).

Reduction (Proposition 4.9 in the paper): x = (r, 0) with 1 <= r <= e^pi, y = r q (cos th, sin th),
0 <= q <= 1, 0 <= th <= pi, 0 <= t <= 1.  With D = Psi(z) - t Psi(x) - (1-t) Psi(y) we have
    F / (t(1-t)) = G := omega (Psi(x) + Psi(y)) - varsigma |x-y|^2 - D / (t(1-t)),
and we prove G > 0 on every box.  For boxes touching t = 0 (or t = 1) the quotient D/t (or D/(1-t)) is
enclosed by the mean value theorem, D/t = <grad Psi(eta), x - y> - (Psi(x) - Psi(y)) with eta on the
segment from y to y + t (x - y).  The cases x = 0 and t in {0,1} are trivial, and y = x gives F >= 0
because Psi >= 0.

Interval arithmetic: every elementary operation is evaluated in double precision and the result is
widened outward by a relative 1e-12 (plus 1e-300), which exceeds the rounding error of the
operation, including the library functions log, sin, cos (accurate to a few ulp).
"""
import time
import numpy as np
c = 0.5
EPS = 1e-12

def W(lo, hi):                       # outward widening
    return lo - EPS*np.abs(lo) - 1e-300, hi + EPS*np.abs(hi) + 1e-300
def add(a, b): return W(a[0] + b[0], a[1] + b[1])
def sub(a, b): return W(a[0] - b[1], a[1] - b[0])
def mul(a, b):
    p = np.stack([a[0]*b[0], a[0]*b[1], a[1]*b[0], a[1]*b[1]])
    p = np.where(np.isnan(p), 0.0, p)
    return W(p.min(0), p.max(0))
def smul(s, a):                      # scalar s >= 0 or < 0
    return W(np.minimum(s*a[0], s*a[1]), np.maximum(s*a[0], s*a[1]))
def sqr(a):
    lo = np.where((a[0] <= 0) & (a[1] >= 0), 0.0, np.minimum(a[0]**2, a[1]**2))
    return W(lo, np.maximum(a[0]**2, a[1]**2))
def log_pos(a):                      # a[0] >= 0
    with np.errstate(divide="ignore"):
        lo = np.where(a[0] > 0, np.log(np.maximum(a[0], 1e-300)), -np.inf)
    return W(lo, np.log(a[1]))
def sin_i(a):
    lo, hi = a; full = (hi - lo >= 2*np.pi) | ~np.isfinite(lo) | ~np.isfinite(hi)
    lo_f = np.where(full, 0.0, lo); hi_f = np.where(full, 0.0, hi)
    s1, s2 = np.sin(lo_f), np.sin(hi_f)
    mn, mx = np.minimum(s1, s2), np.maximum(s1, s2)
    k_max = np.ceil((lo_f - np.pi/2)/(2*np.pi)); has_max = np.pi/2 + 2*np.pi*k_max <= hi_f
    k_min = np.ceil((lo_f + np.pi/2)/(2*np.pi)); has_min = -np.pi/2 + 2*np.pi*k_min <= hi_f
    mx = np.where(has_max | full, 1.0, mx); mn = np.where(has_min | full, -1.0, mn)
    mn, mx = W(mn, mx); return np.maximum(mn, -1.0), np.minimum(mx, 1.0)
def cos_i(a): return sin_i((a[0] + np.pi/2, a[1] + np.pi/2))
def const(v, like): return (np.full_like(like, v), np.full_like(like, v))

def Psi_of_R2(R2):                   # Psi as a function of |xi|^2 (R2 >= 0)
    u = log_pos(R2); h = add(const(1.0, R2[0]), smul(c, sin_i(u)))
    return mul(R2, h)
def grad_factor(R2):                 # 2 (1 + c (sin u + cos u)),  u = ln |xi|^2
    u = log_pos(R2); h = add(const(1.0, R2[0]), smul(c, add(sin_i(u), cos_i(u))))
    return smul(2.0, h)

def G_lower(B, omega, vs):
    r0, r1, q0, q1, t0, t1, a0, a1 = B          # boxes: r, q, theta (a), t
    r = (r0, r1); q = (q0, q1); t = (t0, t1)
    cos_a = (np.cos(a1), np.cos(a0)); cos_a = W(*cos_a)          # cos decreasing on [0, pi]
    s0, s1 = np.sin(a0), np.sin(a1)
    sin_a = (np.minimum(s0, s1), np.where((a0 <= np.pi/2) & (a1 >= np.pi/2), 1.0, np.maximum(s0, s1)))
    sin_a = W(*sin_a); sin_a = (np.maximum(sin_a[0], 0.0), sin_a[1])
    rq = mul(r, q); y1 = mul(rq, cos_a); y2 = mul(rq, sin_a)
    r2 = sqr(r); Px = Psi_of_R2(r2); Py = Psi_of_R2(sqr(rq))
    one = const(1.0, r0)
    d2 = mul(r2, sub(add(one, sqr(q)), smul(2.0, mul(q, cos_a))))
    d2 = (np.maximum(d2[0], 0.0), d2[1])
    base = sub(smul(omega, add(Px, Py)), smul(vs, d2))
    dx1 = sub(r, y1); dx2 = smul(-1.0, y2)                     # d = x - y
    lo = np.empty_like(r0)
    left = t0 <= 0.0; right = t1 >= 1.0; mid = ~(left | right)
    # ---- interior boxes
    if mid.any():
        sl = lambda v: (v[0][mid], v[1][mid])
        tt = (t0[mid], t1[mid]); omt = (1 - t1[mid], 1 - t0[mid])
        z1 = add(mul(tt, sl(r)), mul(omt, sl(y1))); z2 = mul(omt, sl(y2))
        Pz = Psi_of_R2(add(sqr(z1), sqr(z2)))
        D = sub(sub(Pz, mul(tt, sl(Px))), mul(omt, sl(Py)))
        p_end = np.minimum(tt[0]*(1 - tt[0]), tt[1]*(1 - tt[1]))
        p_hi = np.where((tt[0] <= .5) & (tt[1] >= .5), .25, np.maximum(tt[0]*(1 - tt[0]), tt[1]*(1 - tt[1])))
        tp = W(p_end, p_hi); inv = W(1/tp[1], 1/tp[0])
        Q = mul(D, inv)
        nat = sub(sl(base), Q)[0]
        from . import interval_mv as iv_mv           # mean-value (centred) form
        lo[mid] = np.maximum(nat, iv_mv.G_lower_mv(B[:, mid], omega, vs))
    # ---- boxes with t0 = 0: D/t = <grad Psi(eta), d> - (Px - Py), eta = y + T d, T in [0, t1]
    if left.any():
        sl = lambda v: (v[0][left], v[1][left])
        T = (np.zeros(left.sum()), t1[left])
        e1 = add(sl(y1), mul(T, sl(dx1))); e2 = add(sl(y2), mul(T, sl(dx2)))
        g = grad_factor(add(sqr(e1), sqr(e2)))
        dot = add(mul(mul(g, e1), sl(dx1)), mul(mul(g, e2), sl(dx2)))
        Dt = sub(dot, sub(sl(Px), sl(Py)))
        inv = W(np.ones(left.sum()), 1/(1 - t1[left]))
        lo[left] = sub(sl(base), mul(Dt, inv))[0]
    # ---- boxes with t1 = 1: s = 1 - t, D/s = -<grad Psi(eta'), d> + (Px - Py), eta' = x - S d
    if right.any():
        sl = lambda v: (v[0][right], v[1][right])
        S = (np.zeros(right.sum()), 1 - t0[right])
        e1 = sub(sl(r), mul(S, sl(dx1))); e2 = sub(const(0.0, S[1]), mul(S, sl(dx2)))
        g = grad_factor(add(sqr(e1), sqr(e2)))
        dot = add(mul(mul(g, e1), sl(dx1)), mul(mul(g, e2), sl(dx2)))
        Ds = sub(sub(sl(Px), sl(Py)), dot)
        inv = W(np.ones(right.sum()), 1/t0[right])
        lo[right] = sub(sl(base), mul(Ds, inv))[0]
    return lo

def G_point(r, q, a, t, omega, vs):
    def Ps(R2):
        out = np.zeros_like(R2); m = R2 > 0; out[m] = R2[m]*(1 + c*np.sin(np.log(R2[m]))); return out
    y1, y2 = r*q*np.cos(a), r*q*np.sin(a); z1, z2 = t*r + (1-t)*y1, (1-t)*y2
    Px, Py, Pz = Ps(r*r), Ps((r*q)**2), Ps(z1*z1 + z2*z2); d2 = (r - y1)**2 + y2**2
    return omega*(Px + Py) - vs*d2 - (Pz - t*Px - (1-t)*Py)/(t*(1-t))

def prove(omega, vs, batch=200000, max_boxes=3*10**9):
    R1 = np.exp(np.pi)
    # initial partition
    rs = np.exp(np.linspace(0, np.pi, 33)); qs = np.linspace(0, 1, 9); As = np.linspace(0, np.pi, 9)
    ts = np.concatenate([[0, 0.02], np.linspace(0.05, 0.95, 19), [0.98, 1]])
    g = np.meshgrid(np.arange(32), np.arange(8), np.arange(8), np.arange(len(ts)-1), indexing="ij")
    i, j, k, l = [v.ravel() for v in g]
    stack = [np.stack([rs[i], rs[i+1], qs[j], qs[j+1], ts[l], ts[l+1], As[k], As[k+1]])]
    proved = 0; processed = 0; maxdepth_w = []; t_start = time.time(); min_lower = np.inf
    while stack:
        B = stack.pop()
        if B.shape[1] > batch:
            stack.append(B[:, batch:]); B = B[:, :batch]
        lo = G_lower(B, omega, vs); processed += B.shape[1]
        ok = lo > 0
        proved += ok.sum(); min_lower = min(min_lower, float(lo[ok].min()) if ok.any() else np.inf)
        bad = B[:, ~ok]
        if bad.shape[1] == 0: continue
        # sanity: centre values must be positive (otherwise the claim is false)
        cen = [(bad[2*m] + bad[2*m+1])/2 for m in range(4)]
        tc = np.clip(cen[2], 1e-9, 1 - 1e-9)
        gv = G_point(cen[0], cen[1], cen[3], tc, omega, vs)
        if np.any(gv <= 0):
            raise RuntimeError(f"counterexample candidate at {[v[np.argmin(gv)] for v in cen]}")
        # bisect along the dimension with the largest scaled width
        wr = (bad[1] - bad[0])/bad[0]*3.0; wq = (bad[3] - bad[2]); wt = (bad[5] - bad[4])*2.0; wa = (bad[7] - bad[6])
        dim = np.argmax(np.stack([wr, wq, wt, wa]), 0)
        inner = (bad[4] > 0) & (bad[5] < 1)
        if inner.any():                               # split where the derivative bound times the width is largest
            from . import interval_mv as iv_mv
            bi = bad[:, inner]
            Gd = iv_mv.G_dual(bi[0], bi[1], bi[2], bi[3], bi[6], bi[7], bi[4], bi[5], omega, vs)
            hw = [bi[1] - bi[0], bi[3] - bi[2], bi[7] - bi[6], bi[5] - bi[4]]          # r, q, a, t
            contrib = np.stack([h*np.maximum(np.abs(g[0]), np.abs(g[1])) for h, g in zip(hw, Gd.g)])
            contrib = np.where(np.isfinite(contrib), contrib, 1e300)
            order = np.array([0, 1, 3, 2])                                              # map (r,q,a,t) -> (r,q,t,a) indices
            dim[inner] = order[np.argmax(contrib, 0)]
        lo_half = bad.copy(); hi_half = bad.copy()
        for dd in range(4):
            m = dim == dd; midv = (bad[2*dd, m] + bad[2*dd+1, m])/2
            lo_half[2*dd+1, m] = midv; hi_half[2*dd, m] = midv
        stack.append(np.concatenate([lo_half, hi_half], 1))
        if processed > max_boxes: raise RuntimeError("too many boxes")
        if processed % 5_000_000 < batch:
            print(f"  processed {processed:,}  proved {proved:,}  pending {sum(s.shape[1] for s in stack):,}  {time.time()-t_start:.0f}s", flush=True)
    return dict(omega=omega, varsigma=vs, boxes_proved=int(proved), boxes_processed=int(processed),
                smallest_lower_bound=min_lower, seconds=time.time() - t_start)
