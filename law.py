"""Comparable charges: the zeros of N charges at one time, against the law of a random common point of the
light cones of 3 random charges. python3 law.py N samples, or python3 law.py limit triples.
For the limit all the 8 common points of each triple are found, as common eigenvectors of the multiplication
operators on the 8-dimensional quotient, followed by the method of Newton."""
import sys, itertools, numpy as np
grid = np.array([.5, .75, 1, 1.5, 2, 3, 5]); g = np.random.default_rng(0)
def ball(n, R): x = g.normal(size=(n, 3)); return x*(R*g.uniform(size=n)**(1/3)/np.linalg.norm(x, axis=1))[:, None]
def show(X):
    print("radius ", *("%6s" % u for u in grid))
    for nm, r in (("|Im x|", np.linalg.norm(X.imag, axis=1)), ("|Re x|", np.linalg.norm(X.real, axis=1))): print(nm, " ", *("%6.3f" % (r <= u).mean() for u in grid))
mon = [m for m in itertools.product(range(5), repeat=3) if sum(m) <= 4]; idx = {m: i for i, m in enumerate(mon)}
def eight(a, b):
    """the 8 common points of 3 light cones: the kernel of the products of the L_i with the monomials of degree 2"""
    M = [(1-v@v)*np.eye(3)+np.outer(v, v) for v in b]; rows = []
    for A, p in zip(M, a):
        q = {(0, 0, 0): p@A@p}
        for i in range(3):
            e = tuple(int(k == i) for k in range(3)); q[e] = -2*(A@p)[i]
            for j in range(i, 3): h = tuple(x+int(k == j) for k, x in enumerate(e)); q[h] = A[i, j]*(1+(i != j))
        for m in mon:
            if sum(m) <= 2:
                r = np.zeros(len(mon))
                for h, v in q.items(): r[idx[tuple(x+y for x, y in zip(m, h))]] += v
                rows.append(r)
    _, sv, V = np.linalg.svd(np.array(rows)); assert sv[26] > 1e3*sv[27]; K = V[-8:].T
    low = [m for m in mon if sum(m) <= 3]; P = np.linalg.pinv(K[[idx[m] for m in low]])
    T = [P@K[[idx[tuple(x+int(k == i) for k, x in enumerate(m))] for m in low]] for i in range(3)]
    U = np.linalg.eig(T[0]+.37*T[1]+.71*T[2])[1]; W = np.linalg.inv(U); X = np.array([np.diag(W@t@U) for t in T]).T.astype(complex)
    for _ in range(6):
        z = X[:, None]-a; Y = np.einsum('ijk,nik->nij', np.array(M), z); d = np.linalg.solve(2*Y, (Y*z).sum(2)[..., None])[..., 0]; X = X-d
    s = np.linalg.norm(X[:, None]-X[None], axis=2)/(1+np.linalg.norm(X, axis=1))+np.eye(8)
    assert np.abs(d).max() < 1e-8*(1+np.abs(X).max()) and s.min() > 1e-7; return X
if __name__ == "__main__":
    if sys.argv[1] == "limit":
        X = np.concatenate([eight(ball(3, 1), ball(3, .9)) for _ in range(int(sys.argv[2]))]); print("triples", int(sys.argv[2]), "points", len(X)); show(X)
    else:
        from tracker import System
        N, runs = int(sys.argv[1]), int(sys.argv[2]); s = System("zeros", N, 1); p0, S0 = s.solve(verbose=False, batches=1 if N < 5 else 8, stop=1 if N > 4 else 3); Z = []; print("zeros", len(S0), flush=True)
        for run in range(runs):
            a, b, m = ball(N, 1), ball(N, .9), g.uniform(.5, 2, N)*g.choice([-1, 1], N); q1 = s.pack(a, b, m*(1-(b*b).sum(1))); W = np.empty((0, s.n), complex)
            for _ in range(10):             # several detours, until all the zeros are found
                mid = s.params(); U, ok = s.track(S0, p0, mid); V, ok = s.track(U[ok], mid, q1); W = s.dedupe(np.concatenate([W, s.good(V[ok], q1)]))
                if len(W) == len(S0): break
            Z.append(W[:, :3]); print("  sample", run, "zeros", len(W), flush=True)
        print("zeros found %d of %d" % (sum(map(len, Z)), runs*len(S0))); show(np.concatenate(Z))
