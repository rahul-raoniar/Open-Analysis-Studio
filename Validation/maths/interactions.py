"""Symbolic checks of the section on interaction terms in Docs/Maths.md. Needs SymPy.

Every line compares a formula in the notes with what SymPy gets by differentiating the definition.
The script fails if any difference is not exactly zero.
"""
import sys

import sympy as sp

failures = 0


def check(name, difference):
    global failures
    passed = sp.simplify(sp.expand(sp.sympify(difference).doit())) == 0
    failures += not passed
    print(f"{'ok  ' if passed else 'FAIL'} {name}")


b0, b1, b2, b12, g, v, w, c, eta = sp.symbols("b0 b1 b2 b12 g v w c eta", real=True)
b = [b0, b1, b2, b12, g]
F = sp.Function("F")


def row(v, w):
    """The constant, both variables, their product and a covariate."""
    return [sp.Integer(1), v, w, v * w, c]


def index(v, w):
    return sum(p * q for p, q in zip(b, row(v, w)))


def slope(k, at):
    """The k-th derivative of F at an index."""
    return sp.diff(F(eta), eta, k).subs(eta, at) if k else F(at)


# The changes of the row with each variable, d and e in the notes, and with both.
dv = [sp.diff(x, v) for x in row(v, w)]
dw = [sp.diff(x, w) for x in row(v, w)]
both = [sp.diff(x, v, w) for x in row(v, w)]
dot = lambda x: sum(p * q for p, q in zip(b, x))
n = index(v, w)

effect = sp.diff(F(n), v).doit()
check("effect of a number", effect - slope(1, n) * dot(dv))
for j, name in enumerate(b):
    check(f"  its derivative in {name}", sp.diff(effect, name) - (slope(2, n) * dot(dv) * row(v, w)[j] + slope(1, n) * dv[j]))

change = F(index(1, w)) - F(index(0, w))
for j, name in enumerate(b):
    check(f"effect of a category: derivative in {name}",
          sp.diff(change, name) - (slope(1, index(1, w)) * row(1, w)[j] - slope(1, index(0, w)) * row(0, w)[j]))

cross = sp.diff(F(n), v, w).doit()
check("interaction effect, two numbers", cross - (slope(1, n) * dot(both) + slope(2, n) * dot(dv) * dot(dw)))
check("  as eq. (2) of Ai & Norton", cross - (b12 * slope(1, n) + (b1 + b12 * w) * (b2 + b12 * v) * slope(2, n)))
for j, name in enumerate(b):
    x = row(v, w)[j]
    check(f"  its derivative in {name}", sp.diff(cross, name) - (
        slope(2, n) * dot(both) * x + slope(1, n) * both[j] + slope(3, n) * dot(dv) * dot(dw) * x
        + slope(2, n) * (dot(dw) * dv[j] + dot(dv) * dw[j])))

# A number v and a category w from 0 to 1: the change of the effect of v.
at = lambda f, w1: f.subs(w, w1).doit()
mixed = at(effect, 1) - at(effect, 0)
slopes = lambda w1: [sp.sympify(x).subs(w, w1) for x in dv]
check("interaction effect, number and category",
      mixed - (slope(1, index(v, 1)) * dot(slopes(1)) - slope(1, index(v, 0)) * dot(slopes(0))))

# Two categories: the difference of the differences.
double = F(index(1, 1)) - F(index(0, 1)) - F(index(1, 0)) + F(index(0, 0))
for j, name in enumerate(b):
    expected = sum(s * slope(1, index(p, q)) * row(p, q)[j] for s, p, q in ((1, 1, 1), (-1, 0, 1), (-1, 1, 0), (1, 0, 0)))
    check(f"interaction effect, two categories: derivative in {name}", sp.diff(double, name) - expected)

# In a linear model all three are the coefficient of the product.
line = lambda e: e.replace(F, lambda z: z).doit()
for name, e in (("two numbers", sp.diff(line(F(n)), v, w)), ("number and category", sp.diff(line(F(index(v, 1)) - F(index(v, 0))), v)),
                ("two categories", line(double))):
    check(f"linear model, {name}: the coefficient of the product", e - b12)
check("without an interaction the old effect of a number", effect.subs(b12, 0).doit() - b1 * slope(1, n).subs(b12, 0).doit())

# Moving the zero of w changes the coefficient of v, but not that of the product nor the fit.
a = sp.symbols("a", real=True)
moved = index(v, w + a)
p = sp.Poly(sp.expand(moved), v, w)
check("moving w by a: coefficient of v becomes b1 + a b12", p.coeff_monomial(v) - (b1 + a * b12))
check("moving w by a: coefficient of the product stays", p.coeff_monomial(v * w) - b12)

# The derivatives of the two links and of the exponential that the formulas need.
L = 1 / (1 + sp.exp(-eta))
f = L * (1 - L)
check("logit: second derivative", sp.diff(L, eta, 2) - f * (1 - 2 * L))
check("logit: third derivative", sp.diff(L, eta, 3) - f * (1 - 6 * f))
phi = sp.exp(-eta**2 / 2) / sp.sqrt(2 * sp.pi)
check("probit: second derivative", sp.diff(phi, eta) + eta * phi)
check("probit: third derivative", sp.diff(phi, eta, 2) - (eta**2 - 1) * phi)

print(f"{failures} failed")
sys.exit(failures > 0)
