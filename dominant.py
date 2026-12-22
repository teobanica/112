"""One dominant charge: python3 dominant.py [N]. The zeros predicted from the limit points
for small charges eps are polished by Newton's method, and counted."""
import sys, itertools, numpy as np
from math import comb
from tracker import System
from lightcones import L, newton, data
N = int(sys.argv[1]) if len(sys.argv) > 1 else 4
eps = 1e-9; a, b = data(N); m = np.random.default_rng(1).uniform(.5, 2, N)*np.random.default_rng(2).choice([-1, 1], N)
mu = m*(1-(b*b).sum(1)); mu[:-1] *= eps
s = System("zeros", N, 1); D = 2**(N-1)*(sum(3**k*comb(N-1, k) for k in range(4))-N)
w3 = np.exp(2j*np.pi*np.arange(3)/3)
for t in (0., .5, 1.):
    p = a+b*t; start, kind = [], []
    def add(X, r, S):                       # all the signs of the other small charges
        rest = [j for j in range(N-1) if j not in S]
        for sg in itertools.product((1, -1), repeat=len(rest)):
            q = r.copy(); q[rest] *= sg; start.append(np.concatenate([X, q])); kind.append((len(S), X))
    for i in range(N-1):                    # near a small charge
        z = p[i]-p; r = np.sqrt(L(z, b)+0j); H = mu[-1]*z[-1]/r[-1]**3
        u = (mu[i]**2/L(H, b[i])+0j)**.25
        for k in range(4):
            q = r.copy(); q[i] = u*1j**k; x = p[i]-q[i]**3*H/mu[i]; add(x, q, (i,))
    for i, j in itertools.combinations(range(N-1), 2):
        f = lambda U: L((U[:, :1]*(p[i]-p[-1])+U[:, 1:]*(p[j]-p[-1])+p[-1])[:, None]-p[[i, j]], b[[i, j]])
        for U in newton(f, 2, 4):
            X = U[0]*(p[i]-p[-1])+U[1]*(p[j]-p[-1])+p[-1]; z = X-p; r = np.sqrt(L(z, b)+0j)
            g = np.linalg.lstsq(z[[i, j]].T, -mu[-1]*z[-1]/r[-1]**3, rcond=None)[0]
            for k in itertools.product(range(3), repeat=2):
                q = r.copy(); q[[i, j]] = (mu[[i, j]]/g)**(1/3)*w3[list(k)]; add(X, q, (i, j))
    for S in itertools.combinations(range(N-1), 3):
        S = list(S)
        for X in newton(lambda U: L(U[:, None]-p[S], b[S]), 3, 8):
            z = X-p; r = np.sqrt(L(z, b)+0j); g = np.linalg.solve(z[S].T, -mu[-1]*z[-1]/r[-1]**3)
            for k in itertools.product(range(3), repeat=3):
                q = r.copy(); q[S] = (mu[S]/g)**(1/3)*w3[list(k)]; add(X, q, tuple(S))
    U, e = s.polish(np.array(start), s.pack(a, b, mu, t), 12)
    far = max(np.linalg.norm(u[:3]-X) for u, (k, X) in zip(U, kind))
    print("time", t, " branches near", {k: sum(c[0] == k for c in kind) for k in (1, 2, 3)}, "small charges, distinct zeros", len(s.dedupe(U[e < 1e-9])), "expected", D, " largest distance to the limit points", "%.1e" % far, flush=True)
