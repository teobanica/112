"""Exact computations modulo the prime p = 2^31-1, for one choice of 5 charges with rational data.
Exceptional times: in each of the 4 cases the system for (x,t) has no solutions at infinity, and the
characteristic polynomial of the multiplication by t is squarefree modulo p. So the same holds over the
rational numbers: the solutions are simple, with different times, and their number is the product of the degrees.
Thetanulls: the 4x4 minors of the net of quadrics uL_1+vL_2+wL_3 span a space of dimension 12, the space of
all the quartics in u,v,w vanishing at the 3 coordinate points. So the L_i are the only quadrics of rank 3."""
import numpy as np
from itertools import product, combinations
p = 2**31-1
a = [(0, 0, 0), (3, 1, -2), (-1, 2, 5), (2, -3, 1), (1, 4, -2)]
b = [(2, 1, 1), (1, -3, 0), (-1, 2, 2), (0, 1, -3), (3, 0, 1)]     # to be divided by 5
inv = lambda n: pow(int(n) % p, p-2, p)
i5 = inv(5); b = [[x*i5 % p for x in v] for v in b]
# polynomials in x1,x2,x3,t modulo p, as dictionaries
def add(f, g, c=1):
    h = dict(f)
    for m, v in g.items(): h[m] = (h.get(m, 0)+c*v) % p
    return {m: v for m, v in h.items() if v}
def mul(f, g):
    h = {}
    for m, v in f.items():
        for n, w in g.items(): k = tuple(i+j for i, j in zip(m, n)); h[k] = (h.get(k, 0)+v*w) % p
    return {m: v for m, v in h.items() if v}
def dot(f, g):
    h = {}
    for u, v in zip(f, g): h = add(h, mul(u, v))
    return h
one = (0, 0, 0, 0); e = [tuple(int(i == j) for i in range(4)) for j in range(4)]; const = lambda c: {one: c % p}
def det(A):
    h = {}
    for i, j, k, s in ((0, 1, 2, 1), (1, 2, 0, 1), (2, 0, 1, 1), (0, 2, 1, -1), (2, 1, 0, -1), (1, 0, 2, -1)): h = add(h, mul(mul(A[0][i], A[1][j]), A[2][k]), s)
    return h
z = [[add(add({e[k]: 1}, const(-a[i][k])), {e[3]: b[i][k]}, -1) for k in range(3)] for i in range(5)]
W, L = [], []
for i in range(5):                          # W_i = M_i z_i, L_i = z_i.W_i
    g = (1-sum(x*x for x in b[i])) % p; s = dot(z[i], [const(x) for x in b[i]])
    W.append([add(mul(const(g), z[i][k]), mul(const(b[i][k]), s)) for k in range(3)]); L.append(dot(z[i], W[i]))
def reduce(A):
    """row reduction modulo p; returns the reduced rows and the pivots"""
    A = A.copy() % p; piv = []; r = 0
    for c in range(A.shape[1]):
        k = np.nonzero(A[r:, c])[0]
        if len(k) == 0: continue
        A[[r, r+k[0]]] = A[[r+k[0], r]]; A[r] = A[r]*inv(A[r, c]) % p
        i = np.nonzero(A[:, c])[0]; i = i[i != r]; A[i] = (A[i]-A[i, c][:, None]*A[r] % p) % p
        piv.append(c); r += 1
        if r == len(A): break
    return A[:r], piv
def matmul(A, B):
    return sum((A[:, k:k+1]*B[k:k+1] % p for k in range(len(B))), np.zeros((len(A), B.shape[1]), np.int64)) % p
def charpoly(T):
    n = len(T); c = [1]; M = np.eye(n, dtype=np.int64)
    for k in range(1, n+1): A = matmul(T, M); t = int(np.trace(A)) % p*inv(-k) % p; c.append(t); M = (A+t*np.eye(n, dtype=np.int64)) % p
    return c
def gcd(f, g):
    while g:
        f = list(f)
        while len(f) >= len(g):
            c = f[0]*inv(g[0]) % p; f = [(x-c*y) % p for x, y in zip(f, g+[0]*(len(f)-len(g)))][1:]
        while f and f[0] == 0: f = f[1:]
        f, g = g, f
    return f
def certify(name, F):
    deg = [max(map(sum, f)) for f in F]; D = 1+sum(d-1 for d in deg)
    mono = sorted((m for m in product(range(D+1), repeat=4) if sum(m) <= D), key=lambda m: (-sum(m), m)); idx = {m: i for i, m in enumerate(mono)}
    rows = []
    for f, d in zip(F, deg):
        for m in mono:
            if sum(m) <= D-d:
                r = np.zeros(len(mono), np.int64)
                for n, v in f.items(): r[idx[tuple(i+j for i, j in zip(m, n))]] = v
                rows.append(r)
    A, piv = reduce(np.array(rows)); base = [i for i in range(len(mono)) if i not in set(piv)]; n = len(base)
    assert n == np.prod(deg) and all(sum(mono[i]) < D for i in base)        # nothing at infinity
    T = np.zeros((n, n), np.int64)
    for j, i in enumerate(base):
        k = idx[tuple(x+y for x, y in zip(mono[i], e[3]))]
        if k in base: T[base.index(k), j] = 1
        else: T[:, j] = -A[piv.index(k)][base] % p
    c = charpoly(T); d = gcd(c, [x*(n-i) % p for i, x in enumerate(c[:-1])])
    print("%-52s solutions %d, degree of the gcd with the derivative %d" % (name, n, len(d)-1), flush=True); assert len(d) == 1
certify("2 of the 8 points meet", L[:3]+[det(W[:3])])
certify("a 4th light cone", L[:3]+[L[4]])
certify("in the plane of the 3 charges", L[:3]+[det(z[:3])])
certify("in the plane of 2 of them and of the dominant charge", L[:3]+[det([z[0], z[1], z[3]])])
# the net of quadrics, in the coordinates x1,x2,x3,t,h, by the values of the minors at random points
def quadric(i):
    B = np.zeros((3, 5), dtype=object); B[:, :3] = np.eye(3, dtype=int); B[:, 3] = [-x for x in b[i]]; B[:, 4] = [-x for x in a[i]]
    M = np.array([[(1-sum(x*x for x in b[i]))*(j == k)+b[i][j]*b[i][k] for k in range(3)] for j in range(3)], dtype=object); return B.T.dot(M).dot(B) % p
def minor(A):
    A = [[int(x) % p for x in r] for r in A]; d = 1
    for c in range(len(A)):
        k = next((r for r in range(c, len(A)) if A[r][c]), None)
        if k is None: return 0
        if k != c: A[c], A[k] = A[k], A[c]; d = -d
        d = d*A[c][c] % p; q = inv(A[c][c])
        for r in range(c+1, len(A)): f = A[r][c]*q % p; A[r] = [(x-f*y) % p for x, y in zip(A[r], A[c])]
    return d % p
g = np.random.default_rng(1); q = [quadric(i) for i in range(3)]; V = []
for _ in range(20):
    c = [int(x) for x in g.integers(1, p, 3)]; A = sum(x*y for x, y in zip(c, q)) % p
    V.append([minor(np.delete(np.delete(A, i, 0), j, 1)) for i in range(5) for j in range(i, 5)])
r = len(reduce(np.array(V, dtype=np.int64))[1]); print("dimension of the space of the minors of the net:", r, "expected 12"); assert r == 12
