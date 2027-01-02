"""Reference fits of distributions from Python, with the densities of scipy.stats. Prints key,value pairs.

Usage: validate_distributions.py <data folder>
"""
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import scipy.optimize as so
import scipy.special as sc
import scipy.stats as st

from distributions import TRUTH, frozen

data = pd.read_csv(sys.argv[1] + "/distributions.csv")
COUNTS = list(TRUTH)[list(TRUTH).index("poisson"):]




def log_density(kind, p, x):
    """scipy.stats where it has the distribution, and the definition from another one where not."""
    if kind == "kumaraswamy": return st.beta.logpdf(x ** p[0], 1, p[1]) + np.log(p[0]) + (p[0] - 1) * np.log(x)
    if kind == "logitNormal": return st.norm.logpdf(sc.logit(x), *p) - np.log(x) - np.log1p(-x)
    if kind == "zeroInflatedPoisson": return np.log(p[1] * (x == 0) + (1 - p[1]) * st.poisson.pmf(x, p[0]))
    if kind == "zeroInflatedNegativeBinomial": return np.log(p[2] * (x == 0) + (1 - p[2]) * st.nbinom.pmf(x, p[0], p[0] / (p[0] + p[1])))
    if kind == "zeroTruncatedPoisson": return st.poisson.logpmf(x, p[0]) - np.log(-np.expm1(-p[0]))
    # These formulas of scipy lose digits that the derivatives need.
    if kind == "exponentiallyModifiedNormal":
        z, r = (x - p[0]) / p[1], p[1] / p[2]
        return -np.log(p[2]) + r * r / 2 - z * r + sc.log_ndtr(z - r)
    if kind == "negativeBinomial":
        return sc.gammaln(x + p[0]) - sc.gammaln(p[0]) - sc.gammaln(x + 1) + p[0] * np.log(p[0] / (p[0] + p[1])) + x * np.log(p[1] / (p[0] + p[1]))
    d = frozen(kind, p)
    return d.logpmf(x) if kind in COUNTS else d.logpdf(x)


def tails(kind, p, x):
    if kind == "kumaraswamy": b = st.beta(1, p[1]); return b.cdf(x ** p[0]), b.sf(x ** p[0])
    if kind == "logitNormal": b = st.norm(*p); return b.cdf(sc.logit(x)), b.sf(sc.logit(x))
    d = frozen(kind, p)
    return d.cdf(x), d.sf(x)


def quantile(kind, p, q):
    if kind == "kumaraswamy": return st.beta.ppf(q, 1, p[1]) ** (1 / p[0])
    if kind == "logitNormal": return sc.expit(st.norm.ppf(q, *p))
    return frozen(kind, p).ppf(q)


def extrapolate(f, h, levels=5):
    """Richardson's extrapolation of a formula with an error in h², h⁴, …"""
    t = [f(h / 2 ** i) for i in range(levels)]
    for k in range(1, levels): t = [(4 ** k * t[i + 1] - t[i]) / (4 ** k - 1) for i in range(len(t) - 1)]
    return t[0]


def maximize(f, start):
    """Nelder–Mead from the true values, then Newton's steps with extrapolated differences in steps of standard errors."""
    x = so.minimize(lambda p: -f(p) if np.isfinite(f(p)) else 1e300, start, method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-11, "maxiter": 20000, "maxfev": 20000}).x
    n, unit = len(x), np.eye(len(x))
    size = np.maximum(np.abs(x), 1e-2) * 0.02
    for step in range(5):
        def second(i, j):
            a, b = unit[i] * size[i], unit[j] * size[j]
            if i == j: return extrapolate(lambda h: (f(x + h * a) - 2 * f(x) + f(x - h * a)) / h ** 2, 0.12, 4) / size[i] ** 2
            return extrapolate(lambda h: (f(x + h * (a + b)) - f(x + h * (a - b)) - f(x - h * (a - b)) + f(x - h * (a + b))) / (4 * h ** 2), 0.12, 4) / size[i] / size[j]
        h = np.array([[second(min(i, j), max(i, j)) for j in range(n)] for i in range(n)])
        g = np.array([extrapolate(lambda t: (f(x + t * size * unit[i]) - f(x - t * size * unit[i])) / (2 * t), 0.2) / size[i] for i in range(n)])
        if step == 4: break
        x = x - np.linalg.solve(h, g)
        size = 1 / np.sqrt(-np.diag(h))
    return x, np.sqrt(np.diag(np.linalg.inv(-h)))


def reference(kind):
    truth, lines = TRUTH[kind], []
    def out(key, value): lines.append(f"{key},{float(value)!r}")
    x = np.sort(data[kind].to_numpy(float))
    n, key, errors = len(x), f"distributions.{kind}.", None
    f = lambda p: np.sum(log_density(kind, p, x))
    if kind in ("uniform", "discreteUniform"): p = [x[0], x[-1]]
    elif kind == "pareto": p = [x[0], n / np.sum(np.log(x / x[0]))]; errors = [None, p[1] / n ** 0.5]
    elif kind == "laplace": p = list(st.laplace.fit(x)); errors = [p[1] / n ** 0.5] * 2
    elif kind == "asymmetricLaplace":
        # For every value as the location the best scale and asymmetry are found by a search of their own.
        def rest(m):
            r = so.minimize(lambda t: -np.sum(log_density(kind, [m, np.exp(t[0]), np.exp(t[1])], x)), np.log(truth[1:]), method="BFGS", options={"gtol": 1e-9})
            return -r.fun, m, r.x
        near = x[np.abs(x - truth[0]) < 1.5 * x.std()]
        rough = sorted(near, key=lambda m: f([m, *truth[1:]]))[-25:]
        best = max((rest(m) for m in rough), key=lambda t: t[0])
        q = maximize(lambda t: f([best[1], *t]), np.exp(best[2]))[0]
        p = [best[1], *q]
    elif kind == "binomial":
        trials = max(range(int(x[-1]), 300), key=lambda t: st.binom.logpmf(x, t, x.mean() / t).sum())
        p = [trials, x.mean() / trials]
        errors = [None, (p[1] * (1 - p[1]) / (n * trials)) ** 0.5]
    else: p, errors = maximize(f, np.array(truth, float))
    for i, v in enumerate(p):
        out(f"{key}estimate[{i}]", v)
        if errors is not None and errors[i] is not None: out(f"{key}se[{i}]", errors[i])
    l, k = f(p), len(p)
    out(key + "logLik", l)
    out(key + "aic", 2 * k - 2 * l)
    out(key + "aicc", 2 * k - 2 * l + 2 * k * (k + 1) / (n - k - 1))
    out(key + "bic", np.log(n) * k - 2 * l)
    if kind in COUNTS:
        first = {"logarithmic": 1, "zeta": 1, "yuleSimon": 1, "zeroTruncatedPoisson": 1, "discreteUniform": x[0]}.get(kind, 0)
        points = np.arange(first, 100000)
        with np.errstate(divide="ignore"): expected = n * np.exp(log_density(kind, p, points))
        cells, start = [], 0
        for i in range(len(points)):
            rest = n - expected[:i + 1].sum()
            if rest < 5: cells.append((start, None)); break
            if expected[start:i + 1].sum() >= 5: cells.append((start, i + 1)); start = i + 1
        o = np.array([np.sum((x >= points[a]) & (x < points[b] if b else True)) for a, b in cells])
        e = np.array([expected[a:b].sum() if b else n - expected[:a].sum() for a, b in cells])
        df = len(cells) - 1 - k
        out(key + "chi2", np.sum((o - e) ** 2 / e))
        out(key + "df", df)
        if df > 0: out(key + "p", st.chi2.sf(np.sum((o - e) ** 2 / e), df))
    else:
        cdf = lambda v: tails(kind, p, v)[0]
        out(key + "ks", st.kstest(x, cdf).statistic)
        out(key + "cvm", st.cramervonmises(x, cdf).statistic)
        if kind not in ("uniform", "pareto"):
            low, high = tails(kind, p, x)
            out(key + "ad", -n - np.sum((2 * np.arange(1, n + 1) - 1) * (np.log(low) + np.log(high[::-1]))) / n)
        for q in (0.01, 0.5, 0.95): out(f"{key}quantile[{q}]", quantile(kind, p, q))
    return lines


if __name__ == "__main__":
    with Pool(5) as pool:
        for lines in pool.imap(reference, TRUTH): print(*lines, sep="\n")
