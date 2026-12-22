"""Real histories: python3 histories.py N seeds. All the complex zeros of N charges in uniform motion
are followed in time, between real times, along paths in the complex plane. The zeros with real position
are sorted by sign class. The first and last columns are the equilibria in hyperbolic space."""
import sys, numpy as np
from tracker import System
N = int(sys.argv[1]); runs = int(sys.argv[2]) if len(sys.argv) > 2 else 1
times = np.array([-200, -20, -8, -5, -4, -3, -2.5, -2, -1.6, -1.3, -1, -.75, -.5, -.25, 0, .25, .5, .75, 1, 1.3, 1.6, 2, 2.5, 3, 4, 5, 8, 20, 200.])
def classes(U):
    """number of real zeros for each of the sign classes, and their positions"""
    x, r = U[:, :3], U[:, 3:]; out = {}
    real = np.abs(x.imag).max(1) < 1e-7*(1+np.abs(x).max(1))
    for y, d in zip(x[real].real, r[real].real):
        e = tuple(np.sign(d*np.sign(d[0])).astype(int)); out.setdefault(e, []).append(y)
    return out
name = lambda e: "".join("+" if k > 0 else "-" for k in e)
sv, sh = System("zeros", N, 1), System("hyper", N, 1)
pv, Sv = sv.solve(verbose=False); ph, Sh = sh.solve(verbose=False); print("zeros", len(Sv), len(Sh), flush=True)
def move(s, U, p, q):                       # from p to q, by a complex detour, trying again if paths are lost
    n = len(U)
    for _ in range(12):
        m = (p+q)/2
        if np.allclose(p[:-1], q[:-1]): m = m+0j; m[-1] += 1j*s.rng.choice([-1, 1])*abs(q[-1]-p[-1])*s.rng.uniform(.2, .6)
        else: m = s.params()
        V, ok = s.track(U, p, m); W, ok2 = s.track(V[ok], m, q); W, e = s.polish(W[ok2], q); W = s.dedupe(W[e < 1e-9])
        if len(W) == n: return W
    print("   lost", n-len(W)); return W
if __name__ == "__main__":
    for run in range(runs):
        g = np.random.default_rng(100+run); a = g.normal(size=(N, 3)); b = g.normal(size=(N, 3))
        b *= (.9*g.uniform(size=N)**(1/3)/np.linalg.norm(b, axis=1))[:, None]; m = g.uniform(.5, 2, N)*(1-(b*b).sum(1))
        H = classes(move(sh, Sh, ph, sh.pack(a, b, m)))
        U, q = Sv, pv; hist = {}
        for t in times:
            q1 = sv.pack(a, b, m, t); U = move(sv, U, q, q1); q = q1
            for e, xs in classes(U).items(): hist.setdefault(e, {})[t] = len(xs)
        print("run", run, " velocities uniform in the ball of radius 0.9")
        for e in sorted(H, reverse=True):
            c = [hist[e].get(t, 0) for t in times]; v = np.sort([np.linalg.norm(x) for x in H[e]])
            print("  ", name(e), "H3:", len(v), "|", *c, "| limit speeds", np.round(v, 2), flush=True)
