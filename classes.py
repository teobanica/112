"""Exact arithmetic for the count of the events, by intersection theory and by the
order of the product of the determinants, for general N."""
from sympy import symbols, factorial, prod, expand, factor, Poly, binomial, Rational
N = symbols('N')
C = lambda k: prod([(N-1-i) for i in range(k)])/factorial(k)     # binomial(N-1,k)
B = lambda k: prod([(N-i) for i in range(k)])/factorial(k)       # binomial(N,k)
# classes on the space W: T^2=0, H^3 T=1, H^4=1
H, T, Y = symbols('H T Y')
def integral(e):
    e = Poly(expand(e), H, T); s = 0
    for (i, j), c in e.terms():
        if (i, j) in ((4, 0), (3, 1)): s += c
    return s
c1, c2, c3 = H+2*T, H**2+H*T, H**3
def degree(D):
    """D.(2H+2Y)^(N-1) c_3(Q(3Y)), divided by 2^(N-1); D is H, T or Y"""
    tot = 0
    for j, c in ((0, c3), (1, 3*c2), (2, 9*c1), (3, 27)):        # Y^j
        for k in range(6):                                      # H^k Y^(N-1-k)
            y = j+(1 if D == Y else 0)                          # powers of Y still used
            if k == y: tot += C(k)*integral(H**k*c*(1 if D == Y else D))
    return tot
HZ, TZ, YZ = degree(H), degree(T), degree(Y)
HG, TG, YG = HZ-N, TZ-N, YZ                                     # remove the N worldlines
print("zeros      2^(N-1) *", factor(expand(TG)))
print("infinity   2^(N-1) *", factor(expand(HG-TG)))
S = N*(N-1)
F1 = (2*N-5)*HG+3*TG+(N+7)*YG-(3*N-1)*S-108*B(4)-135*B(5)
F2 = 27*S-12*(HG-TG)-9*TG+351*B(3)+405*B(4)
print("events     2^(N-1) *", factor(expand(F1)), " second derivation:", factor(expand(F2)))
for n in range(2, 9):
    f = [expand(e.subs(N, n))*2**(n-1) for e in (TG, F1, HG-TG)]
    ram = f[1]+3*n*(n-1)*2**(n-1)+(216*binomial(n, 3)*2**(n-4) if n > 3 else 0)+(432*binomial(n, 4)*2**(n-5) if n > 4 else 0)
    print(n, "zeros, events, visits to infinity:", f, " genus:", (ram-2*f[0])/2+1)
