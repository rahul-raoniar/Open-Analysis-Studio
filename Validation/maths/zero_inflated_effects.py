"""Symbolic checks of section 13 of Docs/Maths.md: zero-inflated counts with random intercepts. Needs SymPy and NumPy."""
import sys

import numpy as np
import sympy as sp

passed = failed = 0


def check(name, difference):
    global passed, failed
    items = list(difference) if isinstance(difference, (list, tuple, sp.MatrixBase)) else [difference]
    good = all(sp.simplify(d) == 0 for d in items)
    passed, failed = passed + good, failed + (not good)
    print("ok  " if good else "FAIL", name, flush=True)


e, g, r = sp.symbols("eta zeta r", real=True)
y = sp.Symbol("y", positive=True)
alpha = sp.exp(r)
mu = sp.exp(e)
share = 1 / (1 + sp.exp(-g))

# The rows, eq. (147) to (150). c is the logarithm of the count's own probability, any function of eta and r.
c = sp.Function("c")(e, r)
zero = sp.log(share + (1 - share) * sp.exp(c))
R = 1 / (1 + sp.exp(c - g))
Q = 1 - R
c1, cr = c.diff(e), c.diff(r)
check("(149) a zero", sp.exp(zero) - (sp.exp(g) + sp.exp(c)) / (1 + sp.exp(g)))
check("(150) R is the chance that a zero is an extra one", R - share / (share + (1 - share) * sp.exp(c)))
for name, order, want in [
    ("eta", (e,), Q * c1), ("zeta", (g,), R - share), ("r", (r,), Q * cr),
    ("eta eta", (e, e), Q * c.diff(e, e) + R * Q * c1**2), ("eta zeta", (e, g), -R * Q * c1),
    ("eta r", (e, r), Q * c.diff(e, r) + R * Q * c1 * cr), ("zeta zeta", (g, g), R * Q - share * (1 - share)),
    ("zeta r", (g, r), -R * Q * cr), ("r r", (r, r), Q * c.diff(r, r) + R * Q * cr**2)]:
    check(f"(150) a zero, derivative in {name}", sp.diff(zero, *order) - want)
other = c + sp.log(1 - share)
for name, order, want in [("zeta", (g,), -share), ("zeta zeta", (g, g), -share * (1 - share)), ("eta zeta", (e, g), 0), ("eta", (e,), c1)]:
    check(f"(150) a positive count, derivative in {name}", sp.diff(other, *order) - want)

# A zero's log-likelihood falls in eta and rises in zeta, for both count distributions, which (153) relies on.
for name, f in [("Poisson", -mu), ("negative binomial", -sp.log(1 + alpha * mu) / alpha)]:
    check(f"(153) {name}: the slope of log f(0) is -mu / (1 + alpha mu)", f.diff(e) + (mu if name == "Poisson" else mu / (1 + alpha * mu)))
check("(153) the slope of a zero in zeta is (1 - pi)(1 - f0) / (e^zeta + f0) times pi's odds",
      (R - share) - sp.exp(g) * (1 - sp.exp(c)) / ((1 + sp.exp(g)) * (sp.exp(g) + sp.exp(c))))
# A zero is not concave: at mu = 3, pi = 0.05 its second derivative in eta is positive.
value = (Q * c.diff(e, e) + R * Q * c1**2).subs(c, -mu).doit().subs({g: sp.log(sp.Rational(5, 95)), e: sp.log(3)})
check("A zero can be convex in eta", 0 if sp.N(value) > 0 else 1)
value = (R * Q - share * (1 - share)).subs(c, -mu).subs({g: -4, e: sp.log(8)})
check("A zero can be convex in zeta", 0 if sp.N(value) > 0 else 1)

# The gradient and Hessian of a group, eq. (151) and (152), for a zero and a positive count at two points.
# By numbers, because simplifying these sums takes too long.
b, a, l1, l2 = sp.symbols("b a lambda_c lambda_z", real=True)
theta = [b, a, r, l1, l2]
x, z = sp.symbols("x1:3", real=True), sp.symbols("z1:3", real=True)
V, W = [(sp.Rational(1, 2), sp.Rational(-1, 3)), (sp.Rational(-3, 4), sp.Rational(2, 5))], sp.symbols("w1:3", positive=True)
F = [zero.subs(c, -sp.log(1 + alpha * mu) / alpha), 3 * e - (3 + 1 / alpha) * sp.log(1 + alpha * mu) - sp.log(1 + sp.exp(g))]
at = lambda f, i, v: f.subs(dict(zip((e, g), index(i, v))), simultaneous=True)


def index(i, v):
    return x[i] * b + sp.exp(l1) * v[0], z[i] * a + sp.exp(l2) * v[1]


terms = [W[k] * sp.exp(sum(at(F[i], i, V[k]) for i in range(2))) for k in range(2)]
L = sum(terms)
S, H = [], []
for v in V:
    u1, u2 = sp.exp(l1) * v[0], sp.exp(l2) * v[1]
    s, h = sp.zeros(5, 1), sp.zeros(5, 5)
    for i in range(2):
        D = lambda *o: at(sp.diff(F[i], *o), i, v)
        w1, w2 = sp.Matrix([x[i], 0, 0, u1, 0]), sp.Matrix([0, z[i], 0, 0, u2])
        w3 = sp.Matrix([0, 0, 1, 0, 0])
        s += D(e) * w1 + D(g) * w2 + D(r) * w3
        h += D(e, e) * w1 * w1.T + D(g, g) * w2 * w2.T + D(r, r) * w3 * w3.T
        for one, two, d in ((w1, w2, D(e, g)), (w1, w3, D(e, r)), (w2, w3, D(g, r))):
            h += d * (one * two.T + two * one.T)
    h[3, 3] += s[3]
    h[4, 4] += s[4]
    S.append(s)
    H.append(h)
P = [t / L for t in terms]
mean = P[0] * S[0] + P[1] * S[1]
second = sum((P[k] * (H[k] + S[k] * S[k].T) for k in range(2)), sp.zeros(5, 5)) - mean * mean.T

free = theta + list(x) + list(z) + list(W)


def number(expression):
    return sp.lambdify(free, expression, "mpmath")


import mpmath

mpmath.mp.dps = 50
rng = np.random.default_rng(3)
points = [[mpmath.mpf(float(t)) for t in list(rng.normal(size=9)) + list(rng.uniform(0.2, 1, 2))] for _ in range(4)]
logL = sp.log(L)
for name, pairs in (("(151) the gradient of a group", [(logL.diff(t), mean[k]) for k, t in enumerate(theta)]),
                    ("(152) the Hessian of a group", [(logL.diff(theta[j], theta[k]), second[j, k]) for j in range(5) for k in range(j, 5)])):
    worst = 0
    for one, two in pairs:
        one, two = number(one), number(two)
        worst = max(worst, max(abs(one(*p) - two(*p)) for p in points))
    check(f"{name}, 50 digits, at 4 random points: {mpmath.nstr(worst, 2)}", 0 if worst < mpmath.mpf(10) ** -40 else 1)

# Averages over the groups, eq. (156) to (158).
sc, sz, t = sp.symbols("sigma_c sigma_z t", positive=True)
u = sp.Symbol("u", real=True)
check("(156) the average of e^(sigma v)", sp.integrate(sp.exp(sc * u - u**2 / 2), (u, -sp.oo, sp.oo)) / sp.sqrt(2 * sp.pi) - sp.exp(sc**2 / 2))
M = sp.Function("M")(g, t)  # t = sigma_z^2; M_t = M'' / 2 by (57)
heat = lambda f: f.subs(M.diff(t), M.diff(g, g) / 2)
E = sp.exp(e + sp.exp(2 * l1) / 2)
bk, gk = sp.symbols("b_k g_k", real=True)
m = (1 - M) * E
A = E * ((1 - M) * bk - M.diff(g) * gk)
xk = sp.Symbol("x_k", real=True)
check("(158) the effect of a variable in both parts", (m.subs({e: e + bk * xk, g: g + gk * xk}, simultaneous=True).diff(xk).subs(xk, 0).doit() - A))
byT = lambda f: f.diff(t) * 2 * t  # t = e^(2 lambda), so d/dlambda = 2 t d/dt
check("(157) log m in lambda_c", sp.log(E).diff(l1) - sp.exp(2 * l1))
check("(157) log m in lambda_z", heat(byT(sp.log(1 - M))) + t * M.diff(g, 2) / (1 - M))
check("(159) in lambda_c", A.diff(l1) - sp.exp(2 * l1) * A)
Mg = M.diff(g)
got = 2 * t * E * (-(M.diff(g, 2) / 2) * bk - (M.diff(g, 3) / 2) * gk)
check("(159) in lambda_z", got + t * E * (M.diff(g, 2) * bk + M.diff(g, 3) * gk))
zl, xl = sp.symbols("z_l x_l", real=True)
check("(159) in another coefficient of each part", [A.diff(e) * xl - A * xl, A.diff(g) * zl + E * (M.diff(g) * bk + M.diff(g, 2) * gk) * zl])
check("(159) in its own coefficients", [A.diff(bk) - E * (1 - M), A.diff(gk) + E * M.diff(g)])

# When every group is all zeros or all positive: the convexity behind the refusal.
p, f, n = sp.symbols("p f n", positive=True)
gap = p + (1 - p) * f**n - (p + (1 - p) * f) ** n
worst = min(float(gap.subs({p: i / 10, f: j / 10, n: k})) for i in range(1, 10) for j in range(0, 10) for k in range(1, 7))
check("pi + (1-pi) f^n is never below (pi + (1-pi) f)^n on a grid", 0 if worst > -1e-12 else 1)

print(f"{passed} ok, {failed} failed")
sys.exit(failed > 0)
