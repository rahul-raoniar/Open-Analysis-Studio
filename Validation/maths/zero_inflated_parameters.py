"""Symbolic checks of section 16 of Docs/Maths.md: zero-inflated counts with random parameters. Needs SymPy.

Every formula is derived again from the probability of a row and compared at random values, to 30 digits.
"""
import random

import sympy as sp

random.seed(16)
failures = 0


def check(name, difference, times=4):
    global failures
    names, worst = sorted(difference.free_symbols, key=str), 0
    for _ in range(times):
        at = {s: sp.Rational(random.randint(20, 160), 100) * (1 if s.is_positive else random.choice([-1, 1])) for s in names}
        worst = max(worst, float(abs(sp.N(difference.subs(at), 30))))
    failures += worst > 1e-20
    print("ok  " if worst <= 1e-20 else "FAIL", f"{name}: {worst:.0e}")


b, b2, g, g2, lam, r, t, t2, x, x2, z, o = sp.symbols("b b2 g g2 lam r t t2 x x2 z o", real=True)
W = sp.symbols("w1:4", real=True)
G, Y = sp.symbols("g1:4", real=True), 3
sigma, a = sp.exp(lam), sp.exp(r)
logistic = lambda v: 1 / (1 + sp.exp(-v))


def count(kind, y, eta):
    mu = sp.exp(eta)
    if kind == "Poisson":
        return sp.exp(-mu) * mu**y / sp.factorial(y)
    rising = sp.prod([1 / a + k for k in range(y)]) / sp.factorial(y)
    return rising * (1 / (1 + a * mu)) ** (1 / a) * (a * mu / (1 + a * mu)) ** y


for kind in ("Poisson", "NB2"):
    extra = [r] if kind == "NB2" else []
    for y in (0, Y):
        row = lambda e, zeta: sp.log(logistic(zeta) * int(y == 0) + (1 - logistic(zeta)) * count(kind, y, e))
        e, k = sp.symbols("e k", real=True)
        c = sp.log(count(kind, y, e))
        pi, R = logistic(k), 1 / (1 + sp.exp(c - k)) if y == 0 else sp.Integer(0)
        Q = 1 - R
        zeta, eta = t * g + t2 * g2, x * b + z * (b2 + sigma * W[0])
        put = lambda f: f.subs({e: eta, k: zeta}, simultaneous=True)
        # (179): the parameters of the extra zeros enter as further parameters of the row.
        l = row(eta, zeta)
        check(f"(179) {kind}, y = {y}: first derivatives in g", sp.diff(l, g) - put((R - pi) * t))
        check(f"(179) {kind}, y = {y}: g twice", sp.diff(l, g, g2) - put((R * Q - pi * (1 - pi)) * t * t2))
        check(f"(179) {kind}, y = {y}: g and the index", sp.diff(l, g, lam) - put(-R * Q * sp.diff(c, e) * t) * z * sigma * W[0])
        if extra:
            check(f"(179) {kind}, y = {y}: g and r", sp.diff(l, g, r) - put(-R * Q * sp.diff(c, r) * t))
        # (180): one row, so the draws can be averaged before the extra zeros are added.
        etas = [x * b + z * (b2 + sigma * w) for w in W]
        whole = sum(sp.exp(row(v, zeta)) for v in etas) / 3
        apart = logistic(zeta) * int(y == 0) + (1 - logistic(zeta)) * sum(count(kind, y, v) for v in etas) / 3
        check(f"(180) {kind}, y = {y}: one row for each unit", whole - apart)

# (183) to (185): x2 is a variable with a random coefficient that is also in the extra-zero part. Normal and lognormal.
pi = logistic(t * g + x2 * g2)
for name, beta in (("normal", lambda w: b2 + sigma * w), ("lognormal", lambda w: -sp.exp(b2 + sigma * w))):
    means = [sp.exp(o + x * b + x2 * beta(w)) for w in W]
    average = lambda f: sum(m * f(w) for m, w in zip(means, W)) / 3
    E, B = average(lambda w: 1), average(beta)
    m = (1 - pi) * E
    omega = {p: (lambda w, p=p: sp.diff(x * b + x2 * beta(w), p)) for p in (b, b2, lam)}
    for p in omega:
        check(f"(183) {name}: log m in {p}", sp.diff(sp.log(m), p) - average(omega[p]) / E)
    check(f"(183) {name}: log m in g", sp.diff(sp.log(m), g) + pi * t)
    A = (1 - pi) * (B - pi * g2 * E)
    check(f"(184) {name}: effect of a variable in both parts", sp.diff(m, x2) - A)
    for p in omega:
        inside = average(lambda w: beta(w) * omega[p](w) + sp.diff(beta(w), p)) - pi * g2 * average(omega[p])
        check(f"(185) {name}: effect in {p}", sp.diff(A, p) - (1 - pi) * inside)
    for p, v, own in ((g, t, 0), (g2, x2, 1)):
        check(f"(185) {name}: effect in {p}", sp.diff(A, p) + pi * (1 - pi) * (v * (B + (1 - 2 * pi) * g2 * E) + own * E))

print("All checks passed." if failures == 0 else f"{failures} checks failed.")
raise SystemExit(failures > 0)
