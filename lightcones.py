"""The light cones L_i = 0 of a few charges: common points, branch times, flat limit."""
import numpy as np
rng = np.random.default_rng(5)
def data(N):
    a = rng.normal(size=(N, 3)); b = rng.normal(size=(N, 3))
    return a, b*(rng.uniform(.3, .9, size=N)/np.linalg.norm(b, axis=1))[:, None]
def L(z, b): return (1-(b*b).sum(-1))*(z*z).sum(-1)+(b*z).sum(-1)**2
def newton(F, n, target, tries=200000, scale=1.5, batch=4000):
    """all the zeros of a square polynomial system, vectorized over random starting points"""
    out = []
    for _ in range(tries//batch):
        U = (rng.normal(size=(batch, n))+1j*rng.normal(size=(batch, n)))*np.exp(scale*rng.normal(size=(batch, 1)))
        for _ in range(60):
            f = F(U); J = np.empty((batch, n, n), complex); e = 1e-7*(1+np.abs(U))
            for k in range(n): V = U.copy(); V[:, k] += e[:, k]; J[:, :, k] = (F(V)-f)/e[:, k][:, None]
            try: d = np.linalg.solve(J, f[..., None])[..., 0]
            except np.linalg.LinAlgError: d = np.linalg.solve(J+1e-12*np.eye(n), f[..., None])[..., 0]
            U = U-d
        ok = np.linalg.norm(d, axis=1) < 1e-9*(1e-3+np.linalg.norm(U, axis=1))
        for u in U[ok]:
            if all(np.linalg.norm(u-w) > 1e-6*(1e-3+np.linalg.norm(u)) for w in out): out.append(u)
        if len(out) >= target: break
    return np.array(out)
def eight(a, b, t=0): return newton(lambda U: L(U[:, None]-a-b*t, b), 3, 8, scale=1.5)
if __name__ == "__main__":
    a, b = data(3); I = np.eye(3)
    print("common points of 3 light cones at one time:", len(eight(a, b)), "expected 8")
    def branch(U):                          # 3 cones and dependent gradients
        z = U[:, None, :3]-a-b*U[:, None, 3:]; M = (1-(b*b).sum(1))[:, None]*z+b*(b*z).sum(-1)[..., None]
        return np.concatenate([L(z, b), np.linalg.det(M)[:, None]], 1)
    B = newton(branch, 4, 24, scale=1.); print("branch times of the 8 points:", len(B), "expected 24, real ones:", (np.abs(B[:, 3].imag) < 1e-9).sum())
    def plane(U):                           # x in the plane of the 3 sites, on the 3 cones
        t = U[:, 2][:, None, None]; p = a+b*t; x = U[:, :1]*p[:, 0]+U[:, 1:2]*p[:, 1]+(1-U[:, :1]-U[:, 1:2])*p[:, 2]
        return L(x[:, None]-p, b)
    print("points of the plane of 3 charges on their light cones:", len(newton(plane, 3, 24)), "expected 24")
    a4, b4 = data(4)
    print("common points of 4 light cones, over all times:", len(newton(lambda U: L(U[:, None, :3]-a4-b4*U[:, None, 3:], b4), 4, 16)), "expected 16")
    # flat limit: 2 points tend to C+iRn, C-iRn and 6 go to infinity
    n = np.cross(a[1]-a[0], a[2]-a[0]); n /= np.linalg.norm(n)
    C = np.linalg.solve(np.array([2*(a[1]-a[0]), 2*(a[2]-a[0]), n]), [a[1]@a[1]-a[0]@a[0], a[2]@a[2]-a[0]@a[0], n@a[0]]); R = np.linalg.norm(C-a[0])
    for lam in (.3, .1, .03, .01):
        near = newton(lambda U: L(U[:, None]-a, lam*b), 3, 2, scale=.5); near = [x for x in near if np.linalg.norm(x) < 50]
        far = newton(lambda U: L(U[:, None]/lam**2-a, lam*b)*lam**2, 3, 6, scale=1.); far = [x for x in far if np.linalg.norm(x) > .5]
        dist = [min(np.linalg.norm(x-C-s*1j*R*n) for s in (1, -1)) for x in near]
        print("velocities times", lam, " near:", len(near), "at distance", np.round(dist, 5), " far:", len(far), "norms times lambda^2", np.round(np.sort([np.linalg.norm(x) for x in far]), 3))
