"""Checks of section 14 of Docs/Maths.md: Conway-Maxwell-Poisson counts with a random intercept. Needs SymPy and mpmath."""
import sys

import mpmath as mp
import sympy as sp

passed = failed = 0


def check(name, good, note=""):
    global passed, failed
    passed, failed = passed + bool(good), failed + (not good)
    print("ok  " if good else "FAIL", name, note, flush=True)


# The derivatives with symbols. In the family exp(y t - nu l(y)) / Z the moments change by the next higher moments:
# d E[f] / dt = Cov(f, y) and d E[f] / dnu = -Cov(f, l), with l = log y!.
y, l, nu, t, e, z = sp.symbols("y l nu t eta zeta", real=True)
w = [sp.Symbol(f"q{k}", positive=True) for k in range(3)]  # a distribution on three values stands for any distribution
ys, ls = sp.symbols("y1:4", real=True), sp.symbols("l1:4", real=True)
Z = sum(w[k] * sp.exp(ys[k] * t - nu * ls[k]) for k in range(3))
mean = lambda f: sum(f(ys[k], ls[k]) * w[k] * sp.exp(ys[k] * t - nu * ls[k]) for k in range(3)) / Z
mu, L = mean(lambda a, b: a), mean(lambda a, b: b)
central = lambda i, j: mean(lambda a, b: (a - mu) ** i * (b - L) ** j)
V, C, W = central(2, 0), central(1, 1), central(0, 2)
at = {nu: sp.Rational(3, 2), t: sp.Rational(1, 3), **dict(zip(w, (1, 2, 3))), **dict(zip(ys, (0, 1, 3))), **dict(zip(ls, (0, sp.Rational(1, 5), 2)))}
same = lambda a, b: abs(sp.N((a - b).subs(at), 40)) < sp.Float(10) ** -30
check("(162) d log Z", same(sp.log(Z).diff(t), mu) and same(sp.log(Z).diff(nu), -L))
check("(162) the mean", same(mu.diff(t), V) and same(mu.diff(nu), -C))
check("(162) the mean of log y!", same(L.diff(t), C) and same(L.diff(nu), -W))
check("(162) Var(y)", same(V.diff(t), central(3, 0)) and same(V.diff(nu), -central(2, 1)))
check("(162) Cov(y, log y!)", same(C.diff(t), central(2, 1)) and same(C.diff(nu), -central(1, 2)))

# Row derivatives (163) against numerical derivatives of the distribution itself, with 60 digits.
mp.mp.dps = 60


def dist(eta, zeta):
    m, v = mp.exp(eta), mp.exp(zeta)
    size = 40
    guess = mp.log(m) if v == 1 else v * mp.log(max(m + (v - 1) / (2 * v), m / 100)) if v > 1 else mp.log(m) - (1 - v) * mp.log(1 + m)

    def sums(th):
        out, k, term, big = [mp.mpf(0)] * 2, 0, mp.mpf(1), mp.mpf(0)
        rows = []
        while True:
            rows.append(term)
            big = max(big, term)
            k += 1
            term = term * mp.exp(th - v * mp.log(k))
            if k > size and term < big * mp.mpf(10) ** -70:
                return rows
    th = guess
    for _ in range(200):
        r = sums(th)
        S = mp.fsum(r)
        a = mp.fsum(k * x for k, x in enumerate(r)) / S
        b = mp.fsum((k - a) ** 2 * x for k, x in enumerate(r)) / S
        step = mp.log(a / m) * a / b
        th -= max(min(step, 2), -2)
        if abs(step) < mp.mpf(10) ** -52:
            break
    r = sums(th)
    S = mp.fsum(r)
    p = [x / S for x in r]
    lf = [mp.loggamma(k + 1) for k in range(len(p))]
    M = lambda f: mp.fsum(q * f(k, g) for k, (q, g) in enumerate(zip(p, lf)))
    a, b = M(lambda k, g: k), M(lambda k, g: g)
    c = {(i, j): M(lambda k, g, i=i, j=j: (k - a) ** i * (g - b) ** j) for i, j in ((2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2))}
    return th, mp.log(S), b, c


def row(n, eta, zeta):
    th, logZ, _, _ = dist(eta, zeta)
    return n * th - mp.exp(zeta) * mp.loggamma(n + 1) - logZ


def formulas(n, eta, zeta):
    _, _, L, c = dist(eta, zeta)
    m, v = mp.exp(eta), mp.exp(zeta)
    V, C, W, k3, k21, k12 = c[2, 0], c[1, 1], c[0, 2], c[3, 0], c[2, 1], c[1, 2]
    a, b, r = m / V, C / V, n - m
    D = r * b - (mp.loggamma(n + 1) - L)
    return {"eta": r * a, "zeta": v * D, "eta eta": -m * a + r * a * (1 - a * k3 / V), "eta zeta": -v * r * a * (b * k3 - k21) / V,
            "zeta zeta": v * D + v**2 * (r * ((b * k21 - k12) - b * (b * k3 - k21)) / V + b * C - W)}


worst = {}
for n, m, v in ((0, 0.4, 0.3), (3, 1.7, 0.6), (7, 5.2, 1.0), (2, 4.4, 2.5), (1, 1.3, 6.0)):
    x, u = mp.log(m), mp.log(v)
    want = formulas(n, x, u)
    h = mp.mpf(10) ** -10
    f = {(i, j): row(n, x + i * h, u + j * h) for i in (-1, 0, 1) for j in (-1, 0, 1)}
    got = {"eta": (f[1, 0] - f[-1, 0]) / (2 * h), "zeta": (f[0, 1] - f[0, -1]) / (2 * h), "eta eta": (f[1, 0] - 2 * f[0, 0] + f[-1, 0]) / h**2,
           "zeta zeta": (f[0, 1] - 2 * f[0, 0] + f[0, -1]) / h**2, "eta zeta": (f[1, 1] - f[1, -1] - f[-1, 1] + f[-1, -1]) / (4 * h**2)}
    for k in got:
        worst[k] = max(worst.get(k, 0), abs(got[k] - want[k]) / max(1, abs(want[k])))
for k, d in worst.items():
    check(f"(163) derivative in {k}", d < mp.mpf(10) ** -14, f"largest difference {mp.nstr(d, 2)}")

# The special cases: Poisson at nu = 1 and geometric at nu = 0.
g = formulas(4, mp.log(2.5), mp.mpf(0))
check("(163) nu = 1 is Poisson", abs(g["eta"] - 1.5) < 1e-40 and abs(g["eta eta"] + 2.5) < 1e-40)
g = formulas(4, mp.log(2.5), mp.log(mp.mpf(10) ** -12))
check("(163) nu near 0 is geometric", abs(g["eta"] - 1.5 / 3.5) < 1e-9 and abs(g["eta eta"] + 5 * 2.5 / 3.5**2) < 1e-9)
# With nu > 1 a row is not concave in eta, although it has one peak.
second = [formulas(20, mp.log(m), mp.log(mp.mpf(3)))["eta eta"] for m in (0.8, 0.93, 1.1)]
check("(164) a row can be convex in eta when nu > 1", max(second) > 0, "largest second derivative " + mp.nstr(max(second), 3))
x = [formulas(4, mp.log(m), mp.log(mp.mpf(8)))["eta"] for m in (0.5, 1.05, 2, 3.05, 3.9, 4.1, 5.05, 7)]
check("(164) but it only rises before eta = log y and falls after it", all(a > 0 for a in x[:5]) and all(a < 0 for a in x[5:]))
print(f"{passed} ok, {failed} failed")
sys.exit(failed > 0)
