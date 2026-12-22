"""Equilibria in hyperbolic space: the sum of the indices inside the ball against 1-chi(f<0)-mu+nu,
f being the flux on the sphere, and the equilibria outside the ball against the changes of sign of f.
All the zeros are computed, for random charges and for all the signs: python3 flux.py N samples"""
import sys, itertools, numpy as np
from tracker import System
N, runs = int(sys.argv[1]), int(sys.argv[2])
s = System("hyper", N, 1); p0, S0 = s.solve(verbose=False)
def euler_negative(q, b, n=400, m=800):
    """Euler characteristic of the region f<0 on the sphere: faces - edges + vertices of a grid"""
    th = np.pi*(np.arange(n)+.5)/n; ph = 2*np.pi*np.arange(m)/m
    w = np.stack([np.sin(th)[:, None]*np.cos(ph), np.sin(th)[:, None]*np.sin(ph), np.cos(th)[:, None]*np.ones(m)], -1)
    f = sum(qi*(1-bi@bi)/(1-w@bi)**2 for qi, bi in zip(q, b)); A = f < 0
    V = A.sum(); E = (A & np.roll(A, 1, 1)).sum()+(A[1:] & A[:-1]).sum()
    F = (A[1:] & A[:-1] & np.roll(A, 1, 1)[1:] & np.roll(A, 1, 1)[:-1]).sum()
    pole = lambda row, u: int(sum(qi*(1-bi@bi)/(1-u*bi[2])**2 for qi, bi in zip(q, b)) < 0)*(1-row.sum()+(row & np.roll(row, 1)).sum())
    return V-E+F+pole(A[0], 1)+pole(A[-1], -1), f.min() < 0 < f.max()
bad = tot = wrong = 0; inside, outside, chis = [], [], {}
for run in range(runs):
    g = np.random.default_rng(run); b = g.normal(size=(N, 3)); b *= (.9*g.uniform(size=N)**(1/3)/np.linalg.norm(b, axis=1))[:, None]
    m = g.uniform(.5, 2, N); q1 = s.pack(0*b, b, m*(1-(b*b).sum(1))); U = np.empty((0, s.n), complex)
    for _ in range(20):                     # several detours, until all the zeros are found
        mid = s.params(); V, ok = s.track(S0, p0, mid); W, ok = s.track(V[ok], mid, q1); U = s.dedupe(np.concatenate([U, s.good(W[ok], q1)]))
        if len(U) == len(S0): break
    assert len(U) == len(S0)
    x, r = U[:, :3], U[:, 3:]; real = np.abs(x.imag).max(1) < 1e-7*(1+np.abs(x).max(1)); cl = {}
    for y, d in zip(x[real].real, r[real].real): cl.setdefault(tuple(np.sign(d*np.sign(d[0])).astype(int)), []).append(y)
    for e in itertools.product((1, -1), repeat=N-1):
        e = (1,)+e; xs = cl.get(e, [])
        q = m*np.array(e); q = q if q.sum() > 0 else -q; ind = 0; k = 0
        for y in xs:
            if y@y > 1: continue
            z = y-b; Q = (1-(b*b).sum(1))*(z*z).sum(1)+(b*z).sum(1)**2; M = (1-(b*b).sum(1))[:, None]*z+b*(b*z).sum(1)[:, None]; w = q*(1-(b*b).sum(1))/Q**1.5
            ind += int(np.sign(np.linalg.det(w.sum()*np.eye(3)-3*np.einsum('i,ij,ik->jk', w/Q, z, M)))); k += 1
        chi, change = euler_negative(q, b); wrong += (len(xs) > k) != change; chis[chi] = chis.get(chi, 0)+1
        tot += 1; bad += ind != 1-chi-(q > 0).sum()+(q < 0).sum()
        if min(e) > 0: inside.append((1, k, len(xs)-k))
        else: inside.append((0, k, len(xs)-k))
T = np.array(inside)
print("N =", N, " sign classes tested:", tot, " failures of the index formula:", bad, " failures of the criterion for equilibria outside:", wrong, " values of chi(f<0):", chis)
for o, nm in ((1, "one sign"), (0, "both signs")):
    R = T[T[:, 0] == o]; print("  ", nm, len(R), "classes, mean number of limit speeds below c: %.2f, above c: %.2f" % tuple(R[:, 1:].mean(0)), " range of the total", (R[:, 1]+R[:, 2]).min(), (R[:, 1]+R[:, 2]).max())
