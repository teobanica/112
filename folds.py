"""Births and deaths of real equilibria of 3 charges, with proofs of existence: python3 folds.py samples.
The samples are those of births.py. The zeros are x = (u p_1+v p_2+p_3)/(u+v+1), with p_i the positions at the
time t and with weights satisfying u^2 = (m_1/m_3)^2 (A_3/A_1)^3 and v^2 = (m_2/m_3)^2 (A_3/A_2)^3, for
A_i = Q_i(u(p_1-p_i)+v(p_2-p_i)+(p_3-p_i)). The signs of u,v,1 give the sign class. A birth or death is a zero of
F = (G_1,G_2,D) in the variables (u,v,t), D being the Jacobian of (G_1,G_2) in (u,v). The points are first
searched by the method of Newton, then a box around each of them is shown to contain exactly one zero of F, by
the test of Krawczyk with ball arithmetic (python-flint). The data are the exact values of the floating point
numbers. At a zero of F the sign of det DF is the sign of the second derivative of t along the curve."""
import sys, itertools, numpy as np, jax, jax.numpy as jnp
from flint import arb, arb_mat, ctx
jax.config.update("jax_enable_x64", True); ctx.prec = 300
def data(run):
    g = np.random.default_rng(100+run); a = g.normal(size=(3, 3)); b = g.normal(size=(3, 3))
    b *= (.9*g.uniform(size=3)**(1/3)/np.linalg.norm(b, axis=1))[:, None]; return a, b, g.uniform(.5, 2, 3)*(1-(b*b).sum(1))
def H(y, a, b, m, s):                       # y = log|u|, log|v|, arctan t
    w = s*jnp.exp(jnp.array([y[0], y[1], 0.])); P = jnp.cos(y[2])*a+jnp.sin(y[2])*b
    d = w@P-w.sum()*P; A = (1-(b*b).sum(1))*(d*d).sum(1)+(b*d).sum(1)**2
    return y[:2]+1.5*jnp.log(A[:2]/A[2])-jnp.log(m[:2]/m[2])
def K(y, *c): J = jax.jacfwd(H)(y, *c); return jnp.append(H(y, *c), J[0, 0]*J[1, 1]-J[0, 1]*J[1, 0])
@jax.jit
def step(Y, *c):
    def one(y):
        d = jnp.linalg.solve(jax.jacfwd(K)(y, *c), K(y, *c)); return y-d/jnp.maximum(1, jnp.max(jnp.abs(d)/jnp.array([1.2, 1.2, .35]))), jnp.max(jnp.abs(d))
    return jax.vmap(one)(Y)
class Jet:                                  # value, gradient and second derivatives, as balls
    def __init__(s, v, g=None, h=None): s.v = v; s.g = g or [arb(0)]*3; s.h = h or [[arb(0)]*3 for _ in range(3)]
    def __add__(s, o): return Jet(s.v+o.v, [x+y for x, y in zip(s.g, o.g)], [[x+y for x, y in zip(p, q)] for p, q in zip(s.h, o.h)])
    def __mul__(s, o):
        return Jet(s.v*o.v, [s.g[i]*o.v+s.v*o.g[i] for i in range(3)],
                   [[s.h[i][j]*o.v+s.g[i]*o.g[j]+s.g[j]*o.g[i]+s.v*o.h[i][j] for j in range(3)] for i in range(3)])
    def __sub__(s, o): return s+o*Jet(arb(-1))
def F(X, a, b, m):
    V = [Jet(x, [arb(int(i == j)) for j in range(3)]) for i, x in enumerate(X)]; c = lambda x: Jet(arb(float(x))); w = [V[0], V[1], c(1)]
    P = [[c(a[i][k])+V[2]*c(b[i][k]) for k in range(3)] for i in range(3)]; A = []
    for i in range(3):
        d = [w[0]*(P[0][k]-P[i][k])+w[1]*(P[1][k]-P[i][k])+(P[2][k]-P[i][k]) for k in range(3)]; B = [c(x) for x in b[i]]
        e = d[0]*B[0]+d[1]*B[1]+d[2]*B[2]; A.append((c(1)-B[0]*B[0]-B[1]*B[1]-B[2]*B[2])*(d[0]*d[0]+d[1]*d[1]+d[2]*d[2])+e*e)
    q = [c(x)*c(x) for x in m]; G = [q[2]*w[i]*w[i]*A[i]*A[i]*A[i]-q[i]*A[2]*A[2]*A[2] for i in (0, 1)]; g, h = G
    D = g.g[0]*h.g[1]-g.g[1]*h.g[0]; dD = [g.h[0][k]*h.g[1]+g.g[0]*h.h[1][k]-g.h[1][k]*h.g[0]-g.g[1]*h.h[0][k] for k in range(3)]
    p, r = ([P[j][k]-P[0][k] for k in range(3)] for j in (1, 2)); n = [p[i]*r[j]-p[j]*r[i] for i, j in ((1, 2), (2, 0), (0, 1))]
    return [g.v, h.v, D], [g.g, h.g, dD], [x.v for x in A]+[(n[0]*n[0]+n[1]*n[1]+n[2]*n[2]).v]
mid = lambda x: arb(x.mid())
def certify(X, a, b, m, s):
    """a proof that there is exactly one zero of F near X, with the signs s; returns the time and the sign of det DF"""
    X = [arb(float(x)) for x in X]
    for _ in range(9):
        f, J, _ = F(X, a, b, m); d = arb_mat([[mid(x) for x in r] for r in J]).inv()*arb_mat([[mid(x)] for x in f]); X = [mid(X[i]-d[i, 0]) for i in range(3)]
    f, J, _ = F(X, a, b, m); B = arb_mat([[mid(x) for x in r] for r in J]).inv(); B = arb_mat([[mid(B[i, j]) for j in range(3)] for i in range(3)]); rad = arb(10)**-24
    I = [x+arb(0, 1)*rad for x in X]; _, J, pos = F(I, a, b, m); M = B*arb_mat(J); y = B*arb_mat([[x] for x in f])
    for i in range(3): assert abs(y[i, 0])+rad*sum((abs(arb(int(i == j))-M[i, j]) for j in range(3)), arb(0)) < rad
    assert all(x > 0 for x in pos) and I[0]*float(s[0]) > 0 and I[1]*float(s[1]) > 0 and (I[0]+I[1]+1 > 0 or I[0]+I[1]+1 < 0)
    d = arb_mat(J).det(); assert d > 0 or d < 0
    x = [(I[0]*(arb(float(a[0][k]))+I[2]*float(b[0][k]))+I[1]*(arb(float(a[1][k]))+I[2]*float(b[1][k]))+arb(float(a[2][k]))+I[2]*float(b[2][k]))/(I[0]+I[1]+1) for k in range(3)]
    return I[2], 1 if d > 0 else -1, [float(v) for v in x]
if __name__ == "__main__":
    rng = np.random.default_rng(7); runs = int(sys.argv[1]); num = []; B = D = 0; far = 0; odd = []
    for run in range(runs):
        a, b, m = data(run); line = {}; times = []
        for s in itertools.product((1, -1), repeat=2):
            e = np.array([s[0], s[1], 1.]); e *= e[0]; name = "".join("+" if x > 0 else "-" for x in e); w = np.array([*s, 1.]); found = []
            for _ in range(int(sys.argv[2]) if len(sys.argv) > 2 else 4):
                Y = jnp.array(rng.uniform(-1, 1, (4096, 3))*[5, 5, np.pi/2])
                for _ in range(40): Y, d = step(Y, a, b, m, w)
                Y = np.array(Y)[np.asarray(d) < 1e-9]; Y = Y[np.abs(Y[:, :2]).max(1) < 25]
                for y in Y:
                    X = np.array([s[0]*np.exp(y[0]), s[1]*np.exp(y[1]), np.tan(y[2])])
                    if all(np.linalg.norm((X-Z)/(1e-3+np.abs(X))) > 1e-7 for Z in found): found.append(X)
            cert = sorted((certify(X, a, b, m, s) for X in found), key=lambda c: float(c[0])); times += [c[0] for c in cert]
            if cert: line[name] = " ".join("%s %.3f" % ("birth" if c[1] > 0 else "death", float(c[0])) for c in cert)
            if sum(c[1] for c in cert): odd.append((run, name))
            B += sum(c[1] > 0 for c in cert); D += sum(c[1] < 0 for c in cert); far = max([far]+[np.linalg.norm(c[2]) for c in cert])
        times.sort(key=float); assert all(x < y for x, y in zip(times, times[1:])); num.append(len(times))
        print("sample", run, "births and deaths", line, flush=True)
    print("proved: births %d, deaths %d, in %d of %d samples, mean number %.2f, largest %d" % (B, D, np.count_nonzero(num), runs, np.mean(num), max(num)))
    print("largest distance from the origin %.0f, classes with different numbers of births and deaths: %s" % (far, odd))
