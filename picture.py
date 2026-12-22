"""The history of Figure 1: 3 positive charges, the 2 real curves of equilibria followed by arclength in (x,t),
through births and deaths. python3 picture.py writes curve-a.txt and curve-b.txt, with t, x(t)/(1+t^2)^(1/2)."""
import numpy as np
g = np.random.default_rng(102); a = g.normal(size=(3, 3)); b = g.normal(size=(3, 3))
b *= (.9*g.uniform(size=3)**(1/3)/np.linalg.norm(b, axis=1))[:, None]; q = g.uniform(.5, 2, 3); c = 1-(b*b).sum(1)
def field(x, p):
    """the field and its derivative in x, for charges at the points p"""
    z = x-p; M = c[:, None]*z+b*(b*z).sum(1)[:, None]; Q = (z*M).sum(1); w = q*c/Q**1.5
    return w@z, [w[i]*(np.eye(3)-3*np.outer(z[i], M[i])/Q[i]) for i in range(3)]
def zeros(p, n=400):
    out = []
    for x in g.dirichlet(np.ones(3)*.6, size=n)@p:
        for _ in range(80):
            E, D = field(x, p); d = np.linalg.solve(sum(D), E); m = np.linalg.norm(d); x = x-d*min(1, .1*np.linalg.norm(x-p, axis=1).min()/m if m > 0 else 1)
        if m < 1e-10 and all(np.linalg.norm(x-y) > 1e-5 for y in out): out.append(x)
    return out
def curve(x, t, T):
    """follow (x,t) from the time t to the time T > 0"""
    u = np.r_[x, t]; old = np.array([0, 0, 0, 1.]); out = [u]
    while u[3] < T and len(out) < 200000:
        def F(u): E, D = field(u[:3], a+b*u[3]); return E, np.c_[sum(D), -sum(d@v for d, v in zip(D, b))]
        v = np.linalg.svd(F(u)[1])[2][-1]; v *= np.sign(v@old); u = u+.004*np.hypot(1, u[3])*v; old = v
        for _ in range(4): E, D = F(u); u = u-np.linalg.lstsq(D, E, rcond=None)[0]
        out.append(u)
    return np.array(out)
xi = zeros(b); print("limiting velocities", *[np.round(x, 4) for x in xi])
for name, x in zip("ab", zeros(a-60*b)):
    C = curve(x, -60., 60.); t = C[:, 3]; fold = np.where(np.diff(np.sign(np.diff(t))) != 0)[0]+1
    print("curve", name, "from", np.round(C[0, :3]/t[0], 3), "to", np.round(C[-1, :3]/t[-1], 3), " births and deaths at", np.round(np.sort(t[fold]), 3))
    np.savetxt("curve-%s.txt" % name, np.c_[t, C[:, :3]/np.hypot(1, t)[:, None]][::5], fmt="%.5f")
