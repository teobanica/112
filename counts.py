"""Counts by monodromy: python3 counts.py N [events]
zeros at one time and in hyperbolic space, visits to infinity, connectedness of the history,
and, with the option, the events over all times (N=4 takes about 1/2 hour)."""
import sys, numpy as np
from math import comb
from tracker import System
N = int(sys.argv[1])
D = 2**(N-1)*(sum(3**k*comb(N-1, k) for k in range(4))-N)
I = 3*2**(N-1)*(N-1)*(3*N-5)
F = 9*2**N*N*(N-1)*(N-2)*(15*N-29)//16
_, S = System("hyper", N, 1).solve(verbose=False); print("hyperbolic space", len(S), "expected", D, flush=True)
_, S = System("infinity", N, 2).solve(verbose=False); print("visits to infinity", len(S), "expected", I, flush=True)
# connectedness: loops in time only
s = System("zeros", N, 3); p, S = s.solve(verbose=False); print("zeros at one time", len(S), "expected", D, flush=True)
root = np.arange(len(S))
def find(i):
    while root[i] != i: i = root[i]
    return i
for loop in range(40):
    U = S; idx = np.arange(len(S)); q = p; R = np.exp(s.rng.normal())
    for k in range(3):
        q1 = p.copy()
        if k < 2: q1[-1] = p[-1]+R*s.cx(1)[0]
        U, ok = s.track(U, q, q1); U, idx = U[ok], idx[ok]; q = q1
    for i, j in zip(idx, s.index(S, U)):
        a, b = find(i), find(j)
        if a != b: root[a] = b
    comp = len({find(i) for i in range(len(S))})
    if comp == 1: break
print("orbits under loops in time only:", comp, "after", loop+1, "loops", flush=True)
if len(sys.argv) > 2:
    _, S = System("events", N, 2).solve(batches=1 if N < 4 else 24, stop=2)
    print("events", len(S), "expected", F, flush=True)
