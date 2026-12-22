"""Numerical continuation of the complex zeros for charges in uniform motion.

Parameters: sites a (N,3), velocities b (N,3), coefficients m (N), time t, in units c=1.
Unknowns always contain the distances r (N), taken modulo a common sign.
Systems:
  zeros     x, r            E = 0 at the time t
  hyper     x, r            the same with sites equal to the velocities (hyperbolic space)
  events    x, t, r, k      E = 0 and DE.k = 0, over all times
  infinity  X, t, r, c      the zeros at infinity, over all times
"""
import jax, jax.numpy as jnp, numpy as np
from bisect import bisect_left
jax.config.update("jax_enable_x64", True)

class System:
    def __init__(s, kind, N, seed=0):
        s.kind, s.N = kind, N
        s.rng = np.random.default_rng(seed)
        s.v = jnp.array(s.cx(3))
        s.n = {"zeros": N+3, "hyper": N+3, "events": N+7, "infinity": N+5}[kind]
        s.r = slice(3, 3+N) if kind in ("zeros", "hyper") else slice(4, 4+N)
        s.w, s.h = s.cx(N), s.cx(s.n)
        s.Gu = jax.jacfwd(s.G, 0, holomorphic=True)
        s._newton = jax.jit(jax.vmap(s.newton1, (0, None)))
        s._step = jax.jit(jax.vmap(s.step1))
    def cx(s, *sh): return s.rng.normal(size=sh)+1j*s.rng.normal(size=sh)
    def params(s, vel=.6):
        N = s.N
        return np.concatenate([s.cx(3*N), vel*s.cx(3*N), s.cx(N), s.cx(1)])
    def pack(s, a, b, m, t=0): return np.concatenate([np.ravel(a), np.ravel(b), np.ravel(m), [t]]).astype(complex)
    def unpack(s, p):
        N = s.N
        return p[:3*N].reshape(N, 3), p[3*N:6*N].reshape(N, 3), p[6*N:7*N], p[7*N]
    @staticmethod
    def Q(b, z): return (1-jnp.sum(b*b, 1))*jnp.sum(z*z, 1)+jnp.sum(b*z, 1)**2
    def G(s, u, p):
        N = s.N; a, b, m, t = s.unpack(p)
        if s.kind in ("zeros", "hyper"):
            x, r = u[:3], u[3:]
            z = x-b if s.kind == "hyper" else x-a-b*t
            return jnp.concatenate([r**2-s.Q(b, z), (m/r**3)@z])
        if s.kind == "events":
            x, t, r, k = u[:3], u[3], u[4:4+N], u[4+N:]
            z = x-a-b*t; w = m/r**3
            Mz = (1-jnp.sum(b*b, 1))[:, None]*z+b*jnp.sum(b*z, 1)[:, None]
            D = jnp.sum(w[:, None]*(k-3*z*((Mz@k)/r**2)[:, None]), 0)
            return jnp.concatenate([r**2-s.Q(b, z), w@z, D, jnp.array([s.v@k-1])])
        X, t, r, c = u[:3], u[3], u[4:4+N], u[4+N]
        w = m/r**3
        return jnp.concatenate([r**2-s.Q(b, X[None]+0*a), jnp.array([jnp.sum(w)]), w@(a+b*t)-c*X, jnp.array([s.v@X-1])])
    def newton1(s, u, p):
        d = jnp.linalg.solve(s.Gu(u, p), s.G(u, p))
        return u-d, jnp.linalg.norm(d)/(1e-3+jnp.linalg.norm(u))
    def step1(s, u, q, ds, p0, dp):
        act = q < 1; ds = jnp.minimum(ds, 1-q)
        def f(u, q):
            p = p0+q*dp
            return -jnp.linalg.solve(s.Gu(u, p), jax.jvp(lambda y: s.G(u, y), (p,), (dp,))[1])
        k1 = f(u, q); k2 = f(u+ds/2*k1, q+ds/2); k3 = f(u+ds/2*k2, q+ds/2); k4 = f(u+ds*k3, q+ds)
        up = u+ds/6*(k1+2*k2+2*k3+k4); p = p0+(q+ds)*dp
        u1, e1 = s.newton1(up, p); u2, e2 = s.newton1(u1, p)
        ok = (e1 < 1e-5) & (e2 < 1e-9) & jnp.isfinite(e2)
        return (jnp.where(act & ok, u2, u), jnp.where(act & ok, q+ds, q),
                jnp.where(act, jnp.where(ok, jnp.where(e1 < 1e-7, 2*ds, ds), ds/2), ds))
    def track(s, U, p0, p1, maxit=4000):
        """follow the solutions U from p0 to p1 along a segment; returns (solutions, success)"""
        U = np.array(U); m = len(U); q = np.zeros(m); ds = np.full(m, .02); alive = np.ones(m, bool)
        for _ in range(maxit):
            i = np.where((q < 1) & alive)[0]
            if len(i) == 0: break
            size = 1 << int(np.ceil(np.log2(len(i)))); j = np.resize(i, size)
            u, qn, dn = s._step(U[j], q[j], ds[j], np.broadcast_to(p0, (size, len(p0))), np.broadcast_to(p1-p0, (size, len(p0))))
            l = len(i); U[i] = np.asarray(u)[:l]; q[i] = np.asarray(qn)[:l]; ds[i] = np.asarray(dn)[:l]
            alive[i] = ds[i] > 1e-13
        return U, q >= 1
    def polish(s, U, p, k=3):
        for _ in range(k): U, e = s._newton(U, p); U = np.asarray(U)
        return U, np.asarray(e)
    def canon(s, U):
        U = np.array(U); g = np.where((U[:, s.r]@s.w).real < 0, -1, 1)[:, None]; U[:, s.r] *= g
        if s.kind == "infinity": U[:, -1:] *= g
        return U
    def dedupe(s, U):
        ks, ls = [], []
        for u in s.canon(U):
            k = (u@s.h).real; i = bisect_left(ks, k-1e-6); dup = False
            while i < len(ks) and ks[i] < k+1e-6:
                if np.linalg.norm(ls[i]-u) < 1e-7*(1e-2+np.linalg.norm(u)): dup = True; break
                i += 1
            if not dup: j = bisect_left(ks, k); ks.insert(j, k); ls.insert(j, u)
        return np.array(ls)
    def index(s, sols, U):
        """positions of the solutions U in the list sols"""
        A, B = s.canon(sols), s.canon(U)
        return np.array([np.argmin(np.linalg.norm(A-u, axis=1)/(1e-2+np.linalg.norm(u))) for u in B])
    def good(s, U, p):
        U, e = s.polish(U, p)
        return U[np.isfinite(e) & (e < 1e-9) & (np.abs(U[:, s.r]).min(1) > 1e-7)]
    def seeds(s, p, batches=1, size=2048):
        out = []
        for _ in range(batches):
            U = s.cx(size, s.n)*np.exp(.7*s.rng.normal(size=(size, 1)))
            for _ in range(60): U = np.asarray(s._newton(U, p)[0])
            U = U[np.isfinite(U).all(1)]
            U = U[(np.abs(U[:, s.r]).min(1) > 1e-3) & (np.linalg.norm(U, axis=1) < 1e3)]
            if len(U): out.append(s.good(np.resize(U, (size, s.n)), p))
        return s.dedupe(np.concatenate(out))
    def solve(s, p=None, batches=1, stop=3, verbose=True, limit=60):
        """all the solutions at p, by random starting points and then loops in the parameters"""
        p = s.params() if p is None else p
        S = s.seeds(p, batches); quiet = 0; trace = [len(S)]
        while quiet < stop and len(trace) < limit:
            p1, p2 = s.params(), s.params(); U = S; 
            for q0, q1 in ((p, p1), (p1, p2), (p2, p)):
                U, ok = s.track(U, q0, q1); U = U[ok]
            T = s.dedupe(np.concatenate([S, s.good(U, p)]))
            quiet = quiet+1 if len(T) == len(S) else 0; S = T; trace.append(len(S))
            if verbose: print("   ", s.kind, s.N, trace, flush=True)
        return p, S
