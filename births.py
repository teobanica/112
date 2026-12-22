"""The 432 events of 3 charges for real data: python3 births.py runs. The events with real time and real
position are the births and deaths of equilibria. For run 2 the times are written to events.txt."""
import sys, numpy as np
from tracker import System
runs = int(sys.argv[1]); s = System("events", 3, 2); p0, S0 = s.solve(verbose=False); print("events", len(S0), flush=True)
nb = []
for run in range(runs):
    g = np.random.default_rng(100+run); a = g.normal(size=(3, 3)); b = g.normal(size=(3, 3))
    b *= (.9*g.uniform(size=3)**(1/3)/np.linalg.norm(b, axis=1))[:, None]; m = g.uniform(.5, 2, 3)*(1-(b*b).sum(1))
    q1 = s.pack(a, b, m); W = np.empty((0, s.n), complex)
    for _ in range(12):                     # several detours, until all the paths have arrived
        mid = s.params(); U, ok = s.track(S0, p0, mid); V, ok2 = s.track(U[ok], mid, q1); V, e = s.polish(V[ok2], q1)
        V = V[e < 1e-9]; C = np.conj(V); C[:, 7:] /= (C[:, 7:]@np.asarray(s.v))[:, None]   # the data are real
        W = s.dedupe(np.concatenate([W, V, C]))
        if len(W) == 432: break
    x, t, r = W[:, :3], W[:, 3], W[:, 4:7]; real = (np.abs(t.imag) < 1e-8*(1+abs(t))) & (np.abs(x.imag).max(1) < 1e-7*(1+np.abs(x).max(1)))
    c = {}
    for u, d in zip(t[real].real, r[real].real): c.setdefault("".join("+" if k > 0 else "-" for k in d*np.sign(d[0])), []).append(round(float(u), 3))
    if len(W) > 430: nb.append(real.sum()+432-len(W))   # events which are not real come in conjugate pairs
    print("run", run, "events", len(W), "births and deaths at the times", {k: sorted(v) for k, v in c.items()}, flush=True)
    if run == 2: np.savetxt("events.txt", np.c_[t.real, t.imag], fmt="%.4f")
print("runs: %d, with births or deaths: %d, mean number for all the sign classes together: %.2f, largest %d" % (len(nb), np.count_nonzero(nb), np.mean(nb), max(nb)))
