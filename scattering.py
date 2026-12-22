"""Charges which repel each other by the Coulomb law, start at rest and fly apart (c=1). The equilibria of
their retarded field are compared at late times with the ones in hyperbolic space at their final velocities."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
g = np.random.default_rng(4); N = 4; q = g.uniform(.5, 1.5, N); mass = 12*np.ones(N); a0 = g.normal(size=(N, 3))
def acc(a):
    d = a[:, None]-a[None]; r = np.linalg.norm(d, axis=2)+np.eye(N); return ((q[:, None]*q[None]/r**3)[..., None]*d).sum(1)/mass[:, None]
def rhs(l, y):                              # time t = exp(l)-1
    a, v = y.reshape(2, N, 3); return np.exp(l)*np.concatenate([v.ravel(), acc(a).ravel()])
T = 1e6; sol = solve_ivp(rhs, (0, np.log(1+T)), np.concatenate([a0.ravel(), np.zeros(3*N)]), method="DOP853", rtol=1e-12, atol=1e-12, dense_output=True)
def path(t):
    if t <= 0: return a0, 0*a0, 0*a0
    a, v = sol.sol(np.log1p(t)).reshape(2, N, 3); return a, v, acc(a)
a, v, w = path(T); beta = v+T*w; print("final speeds", np.round(np.linalg.norm(beta, axis=1), 3))
def field(t, x):
    E = 0
    for i in range(N):
        u = brentq(lambda u: t-u-np.linalg.norm(x-path(u)[0][i]), -10*(1+t+np.linalg.norm(x)), t, xtol=1e-13*(1+t), rtol=1e-15)
        a, v, w = (z[i] for z in path(u)); R = np.linalg.norm(x-a); n = (x-a)/R; k = (1-n@v)**3
        E = E+q[i]*((1-v@v)*(n-v)/(k*R*R)+np.cross(n, np.cross(n-v, w))/(k*R))
    return E
def hyp(x):
    z = x-beta; g2 = 1-(beta*beta).sum(1); Q = g2*(z*z).sum(1)+(beta*z).sum(1)**2; return ((q*g2/Q**1.5)[:, None]*z).sum(0)
def zero(F, x, h):
    for _ in range(60):
        f = F(x); J = np.array([(F(x+h*e)-F(x-h*e))/(2*h) for e in np.eye(3)]).T; d = np.linalg.solve(J, f); x = x-d*min(1, 1e3*h/np.linalg.norm(d))
        if np.linalg.norm(d) < 1e-9*max(1, np.linalg.norm(x)): return x
    return None
lim = []
for _ in range(400):
    x = zero(hyp, g.dirichlet(np.ones(N))@beta, 1e-5)
    if x is not None and np.linalg.norm(x) < 1 and all(np.linalg.norm(x-y) > 1e-6 for y in lim): lim.append(x)
print("equilibria in hyperbolic space:", len(lim), "speeds", np.round([np.linalg.norm(x) for x in lim], 3))
def drift(x):                               # the coefficient of log t, from the logarithms c_i of the paths
    c = -acc(beta); z = x-beta; g2 = 1-(beta*beta).sum(1); Mz = g2[:, None]*z+beta*(beta*z).sum(1)[:, None]; Q = (z*Mz).sum(1); w = q*g2/Q**1.5
    J = [w[i]*(np.eye(3)-3*np.outer(z[i], Mz[i])/Q[i]) for i in range(N)]; return np.linalg.solve(sum(J), sum(j@v for j, v in zip(J, c)))
d = [drift(y) for y in lim]; print("coefficient of log t:", [round(float(np.linalg.norm(x)), 3) for x in d])
old = None
for t in (1e2, 1e3, 1e4, 1e5):
    X = [zero(lambda x: t*t*field(t, x), t*y, 1e-4*t)-t*y for y in lim]
    print("t = %.0e" % t, " |x-t xi|/log t:", [round(float(np.linalg.norm(x)/np.log(t)), 3) for x in X], end="")
    if old: print("  error of the coefficient, from the last 2 times:", [round(float(np.linalg.norm((x-y)/np.log(10)-c)/np.linalg.norm(c)), 4) for x, y, c in zip(X, old, d)], end="")
    old = X; print()
