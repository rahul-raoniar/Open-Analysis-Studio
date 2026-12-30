"""Checks of the multinomial probit in Docs/Maths.md, section 12: (136) to (145)."""
import itertools

import mpmath as mp
import numpy as np
import scipy.special as sp
import scipy.stats as st
import sympy as sy

ROOT, checks, failed = np.sqrt(2), 0, 0
rng = np.random.default_rng(12)


def check(name, a, b, tolerance=1e-9):
    global checks, failed
    error = np.max(np.abs(np.asarray(a, float) - np.asarray(b, float)))
    checks += 1
    failed += not error <= tolerance
    print(f"{'ok  ' if error <= tolerance else 'FAIL'} {error:8.1e}  {name}")


def normal(x, S):
    """P(u < x) for normal terms with covariance S, by SciPy."""
    return st.multivariate_normal.cdf(x, np.zeros(len(x)), S, maxpts=10 ** 6, abseps=1e-10, releps=1e-10)


def probability(full, y, exponent=25.0, want="log"):
    """(137) by the rule (138): evenly spaced points around the peak. full holds every index, that of the base included."""
    a, C = ROOT * (full[y] - np.delete(full, y)), len(full)
    t = 0.0
    for _ in range(100):
        z = t + a
        r = np.exp(-z * z / 2 - sp.log_ndtr(z)) / np.sqrt(2 * np.pi)
        g, k = -t + r.sum(), 1 + (r * (z + r)).sum()
        t += g / k
        if abs(g) < 1e-10:
            break
    h = np.pi * np.sqrt(2 / (C * exponent))
    n = int(np.ceil(8.5 / h))
    points = t + h * np.arange(-n, n + 1)
    z = points[:, None] + a
    logs = sp.log_ndtr(z)
    G = -points ** 2 / 2 + logs.sum(1)
    top = G.max()
    w = np.exp(G - top)
    value = top + np.log(w.sum() * h / np.sqrt(2 * np.pi))
    if want == "log":
        return value, 2 * n + 1
    w /= w.sum()
    r = np.exp(-z * z / 2 - logs) / np.sqrt(2 * np.pi)
    mean = w @ r
    first = np.zeros(C)
    others = np.delete(np.arange(C), y)
    first[others] = -ROOT * mean
    first[y] = ROOT * mean.sum()
    H = (r * w[:, None]).T @ r - np.outer(mean, mean) - np.diag(w @ (r * (z + r)))      # (139)
    D = np.zeros((C - 1, C))
    D[np.arange(C - 1), others], D[:, y] = -ROOT, ROOT
    return value, first, D.T @ H @ D


# (136), (137): the integral is the probability that every difference has the right sign.
for C in (2, 3, 4):
    full = np.append(0, rng.normal(size=C - 1))
    total = 0
    for y in range(C):
        M = np.delete(np.eye(C), y, axis=0)
        M[:, y] = -1                                              # the others minus the chosen one
        cdf = normal(-M @ full, M @ M.T / 2) if C > 2 else sp.ndtr(full[y] - full[1 - y])
        value = np.exp(probability(full, y, 36)[0])       # a finer step than the app would take, to test (137) alone
        total += value
        check(f"(137) is the normal probability, {C} categories, outcome {y}", value, cdf, 1e-7 if C > 2 else 1e-13)
    check(f"(137) adds up to one, {C} categories", total, 1, 1e-13)

# The covariance of the differences with the base: variance 1 and covariance 1/2, for any base.
s = sy.Rational(1, 2)
for base in range(3):
    M = sy.eye(3)
    M[:, base] = -sy.ones(3, 1)
    M[base, base] = 0
    V = (M * (s * sy.eye(3)) * M.T)
    keep = [i for i in range(3) if i != base]
    check(f"variance 1 and covariance 1/2 of the differences, base {base}", V.extract(keep, keep), [[1, 0.5], [0.5, 1]])

# (139) by differences of the logarithm of (137) in 30 digits.
mp.mp.dps = 30
Phi = lambda z: mp.erfc(-z / mp.sqrt(2)) / 2


def exact(full, y):
    a = [mp.sqrt(2) * (mp.mpf(full[y]) - mp.mpf(f)) for m, f in enumerate(full) if m != y]
    f = lambda t: mp.npdf(t) * mp.fprod(Phi(t + x) for x in a)
    t = mp.mpf(0)
    for _ in range(60):                                           # near the peak, so that the pieces cover it
        r = [mp.npdf(t + x) / Phi(t + x) for x in a]
        t += (-t + sum(r)) / (1 + sum(v * (t + x + v) for v, x in zip(r, a)))
    top = f(t)                                                    # mpmath stops at an absolute error, so the peak is made 1 first
    return mp.log(top) + mp.log(mp.quad(lambda z: f(z) / top, [t + k for k in (-14, -8, -5, -3, -1.5, 0, 1.5, 3, 5, 8, 14)]))


for C, y in ((3, 0), (3, 2), (4, 1)):
    full = np.append(0, np.round(rng.normal(size=C - 1), 3))
    value, first, H = probability(full, y, want="all")
    at = lambda d: exact([mp.mpf(f) + e for f, e in zip(full, d)], y)
    e, zero = mp.mpf("1e-8"), [0] * C
    unit = lambda *own: [sum(v for i, v in own if i == j) for j in range(C)]
    check(f"(139) gradient, {C} categories, outcome {y}", first, [(at(unit((i, e))) - at(unit((i, -e)))) / (2 * e) for i in range(C)], 1e-10)
    check(f"(139) second derivatives, {C} categories, outcome {y}", H, [[(at(unit((i, e), (j, e))) - at(unit((i, e), (j, -e))) - at(unit((i, -e), (j, e))) + at(unit((i, -e), (j, -e)))) / (4 * e * e)
                                                                       for j in range(C)] for i in range(C)], 1e-10)
    check(f"log P is concave in the indices, {C} categories, outcome {y}", max(np.linalg.eigvalsh(H).max(), 0), 0, 1e-12)

# (138): the error of the rule, also for outcomes that are nearly impossible.
sets = []
for C, scale in itertools.product((3, 5, 8), (0.5, 3, 12)):
    for _ in range(4):
        full, y = np.append(0, scale * rng.normal(size=C - 1)), int(rng.integers(C))
        sets.append((full, y, exact(full, y)))
for exponent in (20.0, 25.0, 30.0):
    found = [probability(full, y, exponent) for full, y, _ in sets]
    worst = max(abs(float(value - true)) for (value, _), (_, _, true) in zip(found, sets))
    print(f"     (138) with E = {exponent:.0f}: largest error of log P {worst:.1e}, up to {max(n for _, n in found)} points, smallest log P {float(min(t for *_, t in sets)):.0f}")
    if exponent == 25:
        check("(138), 36 sets of indices with 3, 5 and 8 categories", worst, 0, 1e-9)

# (140): normal random effects only add to the covariance of the errors, so a row from a new group has a normal probability.
b, G = np.array([0.4, -0.3]), np.array([[0.8, 0], [0.3, 0.6]])
q, w = np.polynomial.hermite_e.hermegauss(30)
V = np.array([[a, c] for a in q for c in q])
W = np.array([a * c for a in w for c in w]) / (2 * np.pi)
for y in range(3):
    average = sum(p * np.exp(probability(np.append(0, b + G @ v), y)[0]) for v, p in zip(V, W))
    M = np.delete(np.eye(3), y, axis=0)
    M[:, y] = -1
    S = np.eye(3) / 2
    S[1:, 1:] += G @ G.T
    check(f"(143) average over new groups, outcome {y}", average, normal(-M @ np.append(0, b), M @ S @ M.T), 1e-7)

# (141): changing the scale of everything leaves the probabilities of a free covariance matrix as they were; there are C(C-1)/2 - 1 free numbers.
S, k = np.array([[1, 0.3], [0.3, 1.7]]), 2.3
one = normal([0.4, -0.2], S)
check("(141) the scale has no effect", one, normal([0.4 * k, -0.2 * k], k * k * S), 1e-9)

# (142): GHK is exact on average. For three categories its integral has one dimension, so points of Gauss-Legendre give it without draws.
L, x = np.linalg.cholesky(S), np.array([0.4, -0.2])
u, w = np.polynomial.legendre.leggauss(80)
first = sp.ndtr(x[0] / L[0, 0])
z = sp.ndtri((u + 1) / 2 * first)
check("(142) three categories without draws", (w / 2 * first * sp.ndtr((x[1] - L[1, 0] * z) / L[1, 1])).sum(), one, 1e-6)

print(f"\n{checks} checks, {failed} failed")
raise SystemExit(failed > 0)
