"""Symbolic checks of section 5 of Docs/Maths.md: random parameters. Needs SymPy.

Each line compares a formula of the notes with the same quantity worked out from its definition.
The script fails if any of them differs.
"""
from fractions import Fraction
import sympy as sp

failures = 0


def check(name, difference):
    global failures
    passed = sp.simplify(difference) == 0
    failures += not passed
    print("ok  " if passed else "FAIL", name)


b, m, lam, z, x, w, o, q = sp.symbols("b m lambda z x w o q", real=True)
a, v = sp.symbols("a v", positive=True)
sigma = sp.exp(lam)
s = sp.Symbol("sigma", positive=True)
normal = sp.exp(-w**2 / 2) / sp.sqrt(2 * sp.pi)


# Distributions: mean 0 and variance 1.
def moments(name, pieces):
    check(f"{name}: w has mean 0", sum(sp.integrate(f, (v, *r)) for f, r in pieces))
    check(f"{name}: w has variance 1", sum(sp.integrate(sp.expand(f**2), (v, *r)) for f, r in pieces) - 1)


half = sp.Rational(1, 2)
moments("uniform", [(sp.sqrt(3) * (2 * v - 1), (0, 1))])
moments("triangular", [(sp.sqrt(6) * (sp.sqrt(2 * v) - 1), (0, half)), (sp.sqrt(6) * (1 - sp.sqrt(2 * (1 - v))), (half, 1))])
t = sp.Symbol("t", real=True)
check("triangular: the transformation has the density of a triangle",
      sp.diff((t / sp.sqrt(6) + 1) ** 2 / 2, t) - (1 / sp.sqrt(6)) * (1 + t / sp.sqrt(6)))


# Eq. 85 and 86, in exact fractions, against the numbers printed by Train (2009, pp. 222 to 224).
def halton(p, t):
    value, place = Fraction(0), Fraction(1, p)
    while t:
        t, digit = divmod(t, p)
        value += digit * place
        place /= p
    return value


F = Fraction
check("(85) sequence for 2", int([halton(2, t) for t in range(1, 10)] !=
      [F(1, 2), F(1, 4), F(3, 4), F(1, 8), F(5, 8), F(3, 8), F(7, 8), F(1, 16), F(9, 16)]))
printed = [F(n, 27) for n in (10, 19, 4, 13, 22, 7, 16, 25, 2, 11)]
check("(85) Train's draws for two observations, sequence for 3", int([halton(3, t) for t in range(10, 20)] != printed))
steps = [F(0)]
for power in range(1, 6):
    steps = [u + F(d, 3**power) for d in range(3) for u in steps]
check("(85) equals Train's step by step construction", int(steps != [halton(3, t) for t in range(3**5)]))

# Eq. 87.
eta = x * b + o + z * (m + sigma * w)
check("(87) first derivatives, normal", sp.Matrix([sp.diff(eta, m) - z, sp.diff(eta, lam) - sigma * w * z]).norm())
check("(87) second derivatives, normal", sp.diff(eta, lam, 2) - sigma * w * z)
beta = q * sp.exp(m + sigma * w)
eta = x * b + o + z * beta
check("(87) d m, lognormal", sp.diff(eta, m) - beta * z)
check("(87) d lambda, lognormal", sp.diff(eta, lam) - sigma * w * beta * z)
check("(87) d2 m, lognormal", sp.diff(eta, m, 2) - beta * z)
check("(87) d2 m lambda, lognormal", sp.diff(eta, m, lam) - sigma * w * beta * z)
check("(87) d2 lambda, lognormal", sp.diff(eta, lam, 2) - (sigma * w + sigma**2 * w**2) * beta * z)

# Eq. 88 and 89: two rows, two draws, a lognormal coefficient, an extra parameter, any row function.
r = sp.Symbol("r", real=True)
ell = [sp.Function(f"l{i}") for i in (1, 2)]
xs, zs, ws = sp.symbols("x1:3", real=True), sp.symbols("z1:3", real=True), sp.symbols("w1:3", real=True)
e_ = sp.Symbol("e_", real=True)
theta = [b, m, r, lam]


def parts(draw):
    g, score, hessian = 0, sp.zeros(4, 1), sp.zeros(4, 4)
    for i in range(2):
        value = q * sp.exp(m + sigma * draw)
        index = xs[i] * b + zs[i] * value
        at = lambda f: f.subs(e_, index)
        row = ell[i](e_, r)
        first = sp.Matrix([xs[i], value * zs[i], 0, sigma * draw * value * zs[i]])
        second = sp.zeros(4, 4)
        second[1, 1] = value * zs[i]
        second[1, 3] = second[3, 1] = sigma * draw * value * zs[i]
        second[3, 3] = (sigma * draw + sigma**2 * draw**2) * value * zs[i]
        unit = sp.Matrix([0, 0, 1, 0])
        g += at(row)
        score += at(sp.diff(row, e_)) * first + at(sp.diff(row, r)) * unit
        cross = first * at(sp.diff(row, e_, r)) * unit.T
        hessian += at(sp.diff(row, e_, 2)) * first * first.T + at(sp.diff(row, e_)) * second + cross + cross.T
        hessian += at(sp.diff(row, r, 2)) * unit * unit.T
    return g, score, hessian


draws = [parts(d) for d in ws]
total = sum(sp.exp(g) for g, _, _ in draws)
mean = sum((sp.exp(g) / total * sc for g, sc, _ in draws), sp.zeros(4, 1))
full = sum((sp.exp(g) / total * (h + sc * sc.T) for g, sc, h in draws), sp.zeros(4, 4)) - mean * mean.T
target = sp.log(total / 2)
# Any row function will do, so a definite one with all derivatives is put in and the result evaluated exactly.
example = {ell[0]: lambda e, r: sp.sin(e) + e * r + r**3, ell[1]: lambda e, r: sp.cos(e * r) - e**2 * r}
place = dict(zip([b, m, r, lam, q, *xs, *zs, *ws], map(sp.Rational, "1/3 -1/2 2/5 -1/4 -1 1 3/2 1/2 -2/3 -3/4 5/4".split())))


def number(f):
    for k, g in example.items():
        f = f.replace(k, g)
    return sp.N(f.doit().subs(place), 30)


worst = max(abs(number(sp.diff(target, p)) - number(mean[i])) for i, p in enumerate(theta))
check("(89) gradient of a unit", 0 if worst < 1e-20 else 1)
worst = max(abs(number(sp.diff(target, p, k)) - number(full[i, j])) for i, p in enumerate(theta) for j, k in enumerate(theta))
check("(89) Hessian of a unit", 0 if worst < 1e-20 else 1)

# Eq. 90: three draws with any weights, log likelihood of the unit as a function of sigma.
S, T, W, P = (sp.symbols(f"{n}1:4", real=True) for n in "STWP")
f = sp.log(sum(p * sp.exp(s * u * c + s**2 * u**2 * d / 2) for p, c, d, u in zip(P, S, T, W)))
one = {P[2]: 1 - P[0] - P[1]}
bar = sum(p * u * c for p, u, c in zip(P, W, S))
check("(90) first-order term", (sp.diff(f, s).subs(s, 0) - bar).subs(one))
check("(90) second-order term",
      (sp.diff(f, s, 2).subs(s, 0) - sum(p * u**2 * (c**2 + d) for p, u, c, d in zip(P, W, S, T)) + bar**2).subs(one))

# Eq. 91 to 93.
mu, spread = sp.symbols("mu tau", positive=True)
derivative = sp.integrate(sp.simplify(sp.exp(-(mu + spread * w) ** 2 / 2) / sp.sqrt(2 * sp.pi) * normal), (w, -sp.oo, sp.oo))
closed = (1 + sp.erf(mu / sp.sqrt(1 + spread**2) / sp.sqrt(2))) / 2
check("(91) probit averaged over a normal, derivative in the mean", sp.expand((derivative / sp.diff(closed, mu)).rewrite(sp.erf)) - 1)
c = sp.Symbol("c", positive=True)
s1, s2, a1, a2 = sp.symbols("s1 s2 a1 a2", real=True)
z1sq, z2sq = sp.symbols("Z1 Z2", positive=True)
V = 1 + s1 * z1sq + s2 * z2sq
new = 1 + (c**2 * s1 + (c**2 - 1) * a1) * z1sq + (c**2 * s2 + (c**2 - 1) * a2) * z2sq
check("(92) other variances with the same fit", (c**2 * V - new).subs(z1sq, (1 - a2 * z2sq) / a1))

# Eq. 94 to 97.
B, A = sp.symbols("B A", real=True)
h = sp.sqrt(3) * s
check("(94) uniform share above zero", sp.integrate(1 / (2 * h), (t, 0, B + h)) - (half + B / (2 * h)))
check("(95) triangular share, mean below zero", sp.integrate(1 - t, (t, -A, 1)) - (1 + A) ** 2 / 2)
check("(95) triangular share, mean above zero", 1 - sp.integrate(1 + t, (t, -1, -A)) - (1 - (1 - A) ** 2 / 2))
size = sp.exp(m + s**2 / 2)
moment = lambda k: sp.integrate(sp.exp(k * (m + s * w)) * normal, (w, -sp.oo, sp.oo))
check("(96) mean of a lognormal", moment(1) - size)
check("(96) variance of a lognormal", moment(2) - size**2 - (size * sp.sqrt(sp.exp(s**2) - 1)) ** 2)
logs = m + sigma**2 / 2, m + sigma**2 / 2 + sp.log(sp.exp(sigma**2) - 1) / 2
check("(97) mean", sp.diff(logs[0], lam) - sigma**2)
check("(97) standard deviation",
      sp.diff(logs[1], lam) - sigma**2 - sigma**2 * sp.exp(sigma**2) / (sp.exp(sigma**2) - 1))

# Eq. 99 and 102.
Fn = sp.Function("F")
eta = x * b + z * q * sp.exp(m + sigma * w)
slope = lambda index, order: sp.diff(Fn(e_), e_, order).subs(e_, index)
effect = slope(eta, 1) * beta
check("(99) effect", (sp.diff(Fn(eta), z) - effect).doit())
check("(99) its derivative in lambda",
      (sp.diff(effect, lam) - slope(eta, 2) * beta * (sigma * w * beta * z) - slope(eta, 1) * sigma * w * beta).doit())
G = sp.Function("G")
L = sp.Function("L")(b, r)
xw = sp.symbols("x1:3", real=True)
zed = [sp.exp(r) * (L - k * b) for k in xw]
g = [-sp.diff(G(e_), e_).subs(e_, k) for k in zed]
for name, p, answer in (("b", b, (g[0] * xw[0] + g[1] * xw[1]) / (g[0] + g[1])),
                        ("r", r, -(g[0] * zed[0] + g[1] * zed[1]) / (sp.exp(r) * (g[0] + g[1])))):
    equation = sp.diff(G(zed[0]) + G(zed[1]), p)
    check(f"(102) derivative of the log median in {name}", sp.solve(equation.doit(), sp.diff(L, p))[0] - answer.doit())

# Eq. 100: the exponent of the integrand grows without limit.
check("(100) the integrand has no limit",
      0 if sp.limit(v * sp.exp(m + s * w) - w**2 / 2, w, sp.oo) == sp.oo else 1)

print("All checks passed." if failures == 0 else f"{failures} checks failed.")
raise SystemExit(failures > 0)
