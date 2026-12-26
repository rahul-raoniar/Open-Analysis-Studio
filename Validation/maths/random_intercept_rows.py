"""Symbolic checks of section 2 of Docs/Maths.md: the rows of the count, ordered and duration models. Needs SymPy.

Every line compares a formula in that file with what SymPy gets by differentiating the
definition. The script fails if any difference is not exactly zero.
"""
import sys

import sympy as sp

failures = 0


def report(name, passed):
    global failures
    failures += not passed
    print(f"{'ok  ' if passed else 'FAIL'} {name}")


def check(name, difference):
    report(name, sp.simplify(sp.expand(sp.sympify(difference).doit())) == 0)


eta, r, z, u = sp.symbols("eta r z u", real=True)
mu, alpha, theta, lam, sigma, t, p = sp.symbols("mu alpha theta lambda sigma t p", positive=True)


def by_index(f, order=1):
    """Derivative in the index of a function of mu = exp(index)."""
    for _ in range(order):
        f = mu * sp.diff(f, mu)
    return f


def by_log(f, x, order=1):
    for _ in range(order):
        f = x * sp.diff(f, x)
    return f


# Poisson, eq. 22.
y = sp.symbols("y", integer=True, nonnegative=True)
ll = y * sp.log(mu) - mu
check("Poisson: first derivative", by_index(ll) - (y - mu))
check("Poisson: second derivative", by_index(ll, 2) + mu)

# Negative binomial, eq. 23 to 26, and the distribution in Booth et al. (1.1), whose alpha is 1/alpha here.
for n in (0, 1, 2, 5):
    ll = sum(sp.log(1 + alpha * k) for k in range(n)) - sp.log(sp.factorial(n)) + n * sp.log(mu) - (n + 1 / alpha) * sp.log(1 + alpha * mu)
    a = 1 / alpha
    booth = sp.prod([a + k for k in range(n)]) / sp.factorial(n) * (mu / (mu + a))**n
    check(f"negative binomial, y = {n}: distribution",
          sp.simplify(sp.exp(sp.expand_log(ll + a * sp.log(1 + alpha * mu), force=True)) - booth))
    d = 1 + alpha * mu
    log = sp.log(d) / alpha
    formulas = {
        "first derivative": (by_index(ll), (n - mu) / d),
        "second derivative": (by_index(ll, 2), -mu * (1 + alpha * n) / d**2),
        "index and log alpha": (by_log(by_index(ll), alpha), -alpha * mu * (n - mu) / d**2),
        "log alpha": (by_log(ll, alpha), sum(alpha * k / (1 + alpha * k) for k in range(n)) + log - (1 + alpha * n) * mu / d),
        "log alpha twice": (by_log(ll, alpha, 2), sum(alpha * k / (1 + alpha * k)**2 for k in range(n)) + mu / d - log
                            - alpha * mu * (n - mu) / d**2)}
    for name, (exact, formula) in formulas.items():
        check(f"negative binomial, y = {n}: {name}", exact - formula)

# Poisson-Lindley, eq. 27 to 29. The index is a function of theta here.
lindley = theta**2 / (theta + 1) * (lam + 1) * sp.exp(-lam * theta)
for n in (0, 1, 4):
    mixed = sp.integrate(sp.expand(lindley * lam**n * sp.exp(-lam) / sp.factorial(n)), (lam, 0, sp.oo))
    check(f"Poisson-Lindley, y = {n}: distribution", mixed - theta**2 * (n + theta + 2) / (1 + theta)**(n + 3))
index = sp.log((theta + 2) / (theta * (theta + 1)))
check("Poisson-Lindley: mean", sp.integrate(sp.expand(lam * lindley), (lam, 0, sp.oo)) - sp.exp(index))
Y = sp.symbols("Y", nonnegative=True)
ll = 2 * sp.log(theta) + sp.log(Y + theta + 2) - (Y + 3) * sp.log(1 + theta)
slope = sp.diff(index, theta)
first = sp.diff(ll, theta) / slope
second = sp.diff(first, theta) / slope
m1 = 1 / (theta + 2) - 1 / theta - 1 / (theta + 1)
m2 = 1 / theta**2 + 1 / (theta + 1)**2 - 1 / (theta + 2)**2
l1 = 2 / theta + 1 / (Y + theta + 2) - (Y + 3) / (1 + theta)
l2 = -2 / theta**2 - 1 / (Y + theta + 2)**2 + (Y + 3) / (1 + theta)**2
check("Poisson-Lindley: first derivative", sp.together(first - l1 / m1))
check("Poisson-Lindley: second derivative", sp.together(second - (l2 / m1**2 - l1 * m2 / m1**3)))
top, bottom = sp.fraction(sp.factor(sp.together(second)))
signs = [{sp.sign(c) for c in sp.Poly(part, theta, Y).coeffs()} for part in (top, bottom)]
report("Poisson-Lindley: the second derivative is negative for every y and theta",
       all(len(s) == 1 for s in signs) and signs[0] != signs[1])

# Ordered categories, eq. 30 to 32, for any distribution function.
F = sp.Function("F")
high, low = sp.symbols("high low", real=True)


def f(at, order=1):
    return sp.diff(F(z), z, order).subs(z, at).doit()


T, S = high - eta, low - eta
P = F(T) - F(S)
ll = sp.log(P)
a, b = f(T) / P, -f(S) / P
aa, bb = f(T, 2) / P - a**2, -f(S, 2) / P - b**2
for name, variables, formula in (
        ("first derivative", (eta,), -(a + b)), ("second derivative", (eta, eta), aa + bb - 2 * a * b),
        ("upper cut-point", (high,), a), ("lower cut-point", (low,), b),
        ("upper twice", (high, high), aa), ("lower twice", (low, low), bb), ("both cut-points", (high, low), -a * b),
        ("index and upper", (eta, high), a * b - aa), ("index and lower", (eta, low), a * b - bb)):
    exact = sp.diff(ll, *variables).doit()
    check(f"ordered: {name}", sp.together(exact - formula))

# Durations: the rows of the table, and eq. 34 to 36 for any distribution of W.
q = sp.exp(z) / (1 + sp.exp(z))
phi = sp.exp(-z**2 / 2) / sp.sqrt(2 * sp.pi)
tail = sp.erfc(z / sp.sqrt(2)) / 2
hazard = phi / tail
for name, density, survival, ended, censored in (
        ("Weibull", sp.exp(z - sp.exp(z)), sp.exp(-sp.exp(z)), (1 - sp.exp(z), -sp.exp(z)), (-sp.exp(z), -sp.exp(z))),
        ("log-normal", phi, tail, (-z, -1), (-hazard, -hazard * (hazard - z))),
        ("log-logistic", sp.exp(z) / (1 + sp.exp(z))**2, 1 / (1 + sp.exp(z)), (1 - 2 * q, -2 * q * (1 - q)), (-q, -q * (1 - q)))):
    check(f"{name}: the density is minus the slope of the survival function", density + sp.diff(survival, z))
    for state, function, formulas in (("ended", density, ended), ("censored", survival, censored)):
        for order in (1, 2):
            check(f"{name}, {state}: derivative {order}", sp.diff(sp.log(function), z, order) - formulas[order - 1])
g = sp.Function("g")
Z = sp.exp(r) * (sp.log(t) - eta)
for e in (1, 0):
    ll = g(Z) + e * (r - sp.log(t))
    d1, d2 = (sp.diff(g(z), z, k).subs(z, Z).doit() for k in (1, 2))
    shape = sp.exp(r)
    for name, variables, formula in (
            ("first derivative", (eta,), -shape * d1), ("second derivative", (eta, eta), shape**2 * d2),
            ("log p", (r,), Z * d1 + e), ("index and log p", (eta, r), -shape * (d1 + Z * d2)),
            ("log p twice", (r, r), Z * d1 + Z**2 * d2)):
        check(f"durations, {'ended' if e else 'censored'}: {name}", sp.diff(ll, *variables).doit() - formula)
# The Weibull hazard with a group effect u on log time.
survival = sp.exp(-sp.exp(p * (sp.log(t) - eta - u)))
hazard = sp.simplify(-sp.diff(survival, t) / survival)
check("Weibull: the group effect multiplies the hazard by exp(-pu)", sp.simplify(hazard / hazard.subs(u, 0) - sp.exp(-p * u)))

# Averages over the groups, eq. 37, and the correlation, eq. 42.
v = sp.symbols("v", real=True)
normal = sp.exp(-v**2 / 2) / sp.sqrt(2 * sp.pi)
mean = sp.integrate(sp.exp(eta + sigma * v) * normal, (v, -sp.oo, sp.oo))
check("expected count over all groups", mean - sp.exp(eta + sigma**2 / 2))
check("its derivative in log sigma", by_log(sp.exp(eta + sigma**2 / 2), sigma) - sigma**2 * sp.exp(eta + sigma**2 / 2))
C = sp.symbols("C", positive=True)
rho = sigma**2 / (sigma**2 + C / p**2)
check("logit of the intraclass correlation", sp.expand_log(sp.log(sp.simplify(rho / (1 - rho))), force=True)
      - (2 * sp.log(sigma) + 2 * sp.log(p) - sp.log(C)))
gumbel = [sp.Integral(sp.log(lam)**k * sp.exp(-lam), (lam, 0, sp.oo)).evalf(20) for k in (1, 2)]
report("W has variance pi^2/6 in the Weibull model (numerically, to 1e-12)",
       abs(gumbel[1] - gumbel[0]**2 - (sp.pi**2 / 6).evalf(20)) < 1e-12)

print(f"\n{failures} failures")
sys.exit(failures > 0)
