"""Reference results from Python for models with random slopes (Docs/Maths.md, section 3). Prints key,value pairs.

The integral over the random effects of each route uses adaptive Gauss-Hermite quadrature in as many dimensions,
where the app sums over a grid and R uses Gauss-Legendre points. Derivatives of the rows are numerical.
Usage: validate_slopes.py <data folder> [name of one model]
"""
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.optimize
import scipy.special as sp
import scipy.stats as st

CRIT = st.norm.ppf(0.975)
COMFORT = ["Low", "Medium", "High", "Very high"]
VARIABLES, REFERENCES = ["traffic_thousands", "curvature", "surface", "median"], {"surface": "Good", "median": "No"}
AT = {"traffic_thousands": 12, "curvature": 3, "surface": "Poor", "median": "Yes"}
# Name, model, variables with random slopes, random intercept, correlated.
CASES = [(f"{m}.routes", m, ["curvature"], True, True) for m in (
    "logit", "probit", "poisson", "negativeBinomial", "poissonLindley", "orderedLogit", "orderedProbit", "exponential",
    "weibull", "logNormal", "logLogistic")] + [
    ("logit.routes.independent", "logit", ["curvature"], True, False),
    ("poisson.routes.alone", "poisson", ["curvature"], False, True),
    ("orderedLogit.routes.category", "orderedLogit", ["surface"], True, True),
    ("weibull.routes.three", "weibull", ["traffic_thousands", "curvature"], True, False)]
OFFSETS, WEIGHTS = np.array([1, 2, 3, 4]), np.array([4 / 5, -1 / 5, 4 / 105, -1 / 280])


def slope(f, h):
    """The derivative of f at zero, by eighth-order central differences."""
    return sum(w * (f(k * h) - f(-k * h)) for k, w in zip(OFFSETS, WEIGHTS)) / h


class Model:
    references = REFERENCES

    def __init__(self, folder, model, slopes, intercept, correlated):
        with open(os.path.join(folder, "routes.csv")) as f:
            table = [r for r in csv.DictReader(f) if "NA" not in r.values()]
        column = lambda v: np.array([r[v] for r in table])
        self.model, self.n = model, len(table)
        self.is_binary = model in ("logit", "probit")
        self.is_count = model in ("poisson", "negativeBinomial", "poissonLindley")
        self.is_ordered = model in ("orderedLogit", "orderedProbit")
        self.is_duration = not (self.is_binary or self.is_count or self.is_ordered)
        self.q = {"negativeBinomial": 1, "orderedLogit": 3, "orderedProbit": 3, "weibull": 1, "logNormal": 1, "logLogistic": 1}.get(model, 0)
        self.names, self.group = np.unique(column("route"), return_inverse=True)
        assert np.all(np.diff(self.group) >= 0)
        self.first = np.searchsorted(self.group, np.arange(len(self.names)))
        self.y = column("crashes").astype(float)
        self.sign = np.where(column("speeding") == "Yes", 1.0, -1.0)
        self.grade = np.array([COMFORT.index(c) for c in column("comfort")])
        self.t, self.ended = column("clearance_min").astype(float), column("cleared") == "Yes"
        self.offset = np.log(column("length_km").astype(float)) if self.is_count else np.zeros(self.n)
        X, self.labels, self.blocks = [np.ones(self.n)], ["Constant"], {}
        x = [1.0]
        for v in VARIABLES:
            self.blocks[v] = []
            for level in sorted(set(column(v)) - {REFERENCES[v]}) if v in REFERENCES else [None]:
                self.blocks[v].append(len(X))
                X.append(column(v).astype(float) if level is None else (column(v) == level).astype(float))
                self.labels.append(v if level is None else f"{v}={level}")
                x.append(AT[v] if level is None else float(AT[v] == level))
        self.X, self.x = np.column_stack(X), np.array(x)[None, :]
        self.random = ([0] if intercept else []) + [j for v in slopes for j in self.blocks[v]]
        self.slopes, self.correlated = slopes, correlated
        self.F, self.log_F = (sp.expit, sp.log_expit) if model in ("logit", "orderedLogit") else (sp.ndtr, sp.log_ndtr)

    # Rows

    def log_survival(self, z):
        return {"logNormal": lambda: sp.log_ndtr(-z), "logLogistic": lambda: sp.log_expit(-z)}.get(self.model, lambda: -np.exp(z))()

    def log_count(self, y, eta, r):
        if self.model == "poisson":
            return y * eta - np.exp(eta) - sp.gammaln(y + 1)
        if self.model == "poissonLindley":
            m = np.exp(eta)
            t = (1 - m + np.sqrt((m - 1) ** 2 + 8 * m)) / (2 * m)
            return 2 * np.log(t) + np.log(y + t + 2) - (y + 3) * np.log1p(t)
        a = np.exp(-r[0])
        return (sp.gammaln(y + a) - sp.gammaln(a) - sp.gammaln(y + 1) + a * sp.log_expit(-eta - r[0]) + y * sp.log_expit(eta + r[0]))

    def rows(self, eta, r):
        """Log-likelihoods, with one row of eta for every row of the data."""
        if self.is_binary:
            return self.log_F(self.sign[:, None] * eta)
        if self.is_count:
            return self.log_count(self.y[:, None], eta, r)
        if self.is_ordered:
            cuts = np.concatenate(([-np.inf], r, [np.inf]))
            low, high = cuts[self.grade][:, None] - eta, cuts[self.grade + 1][:, None] - eta
            low, high = np.where(low > 0, -high, low), np.where(low > 0, -low, high)
            top = self.log_F(high)
            return top + np.log(-np.expm1(self.log_F(low) - top))
        log_p, log_t, ended = r[0] if self.q else 0.0, np.log(self.t)[:, None], self.ended[:, None]
        z = np.exp(log_p) * (log_t - eta)
        density = {"logNormal": lambda: -z * z / 2 - np.log(2 * np.pi) / 2,
                   "logLogistic": lambda: sp.log_expit(z) + sp.log_expit(-z)}.get(self.model, lambda: z - np.exp(z))()
        return np.where(ended, density + log_p - log_t, self.log_survival(z))

    def score(self, eta, r):
        """The derivatives of `rows` in eta, and in each of the parameters r."""
        if self.is_binary:
            z = self.sign[:, None] * eta
            m = sp.expit(-z) if self.model == "logit" else np.exp(-z * z / 2 - np.log(2 * np.pi) / 2 - sp.log_ndtr(z))
            return self.sign[:, None] * m, []
        if self.is_count:
            y, m = self.y[:, None], np.exp(eta)
            if self.model == "poisson":
                return y - m, []
            if self.model == "poissonLindley":
                t = (1 - m + np.sqrt((m - 1) ** 2 + 8 * m)) / (2 * m)  # m = (t + 2) / (t (t + 1))
                return (2 / t + 1 / (y + t + 2) - (y + 3) / (1 + t)) / (1 / (t + 2) - 1 / t - 1 / (t + 1)), []
            a = np.exp(-r[0])
            by_a = sp.digamma(y + a) - sp.digamma(a) + np.log(a / (a + m)) + (m - y) / (a + m)
            return (y - m) * a / (a + m), [-a * by_a]
        if self.is_ordered:
            cuts = np.concatenate(([-np.inf], r, [np.inf]))
            low, high = cuts[self.grade][:, None] - eta, cuts[self.grade + 1][:, None] - eta
            value = self.rows(eta, r)

            def part(z):
                with np.errstate(invalid="ignore"):
                    log_f = sp.log_expit(z) + sp.log_expit(-z) if self.model == "orderedLogit" else -z * z / 2 - np.log(2 * np.pi) / 2
                return np.where(np.isfinite(z), np.exp(np.where(np.isfinite(z), log_f, -np.inf) - value), 0.0)
            above, below, g = part(high), part(low), self.grade[:, None]
            return below - above, [above * (g == c) - below * (g == c + 1) for c in range(3)]
        p, ended = np.exp(r[0]) if self.q else 1.0, self.ended[:, None]
        z = p * (np.log(self.t)[:, None] - eta)
        if self.model == "logNormal":
            by_z = np.where(ended, -z, -np.exp(-z * z / 2 - np.log(2 * np.pi) / 2 - sp.log_ndtr(-z)))
        elif self.model == "logLogistic":
            by_z = np.where(ended, 1, 0) - np.where(ended, 2, 1) * sp.expit(z)
        else:
            by_z = np.where(ended, 1, 0) - np.exp(z)
        return -p * by_z, [z * by_z + ended] if self.q else []

    # Likelihood

    def entries(self, d):
        return [(k, m) for k in range(d) for m in range(k + 1) if self.correlated or k == m]

    def split(self, p, d):
        e = self.entries(d)
        k = len(p) - self.q - len(e)
        G = np.zeros((d, d))
        for (a, b), value in zip(e, p[k + self.q:]):
            G[a, b] = np.exp(value) if a == b else value
        return p[:k], p[k:k + self.q], G

    def totals(self, a):
        return np.add.reduceat(a, self.first, axis=0)  # the rows are in the order of the routes

    def likelihood(self, p, columns, random, count=None, want="score"):
        """The log-likelihood with its gradient, or with want="effects" the mean random effects of each route."""
        d, J = len(random), len(self.names)
        b, r, G = self.split(p, d)
        X = self.X[:, [c for c in columns if c > 0]] if self.is_ordered else self.X[:, columns]
        index = X @ b + self.offset
        if d:
            C, v = self.X[:, random] @ G, np.zeros((J, d))
            for _ in range(200):  # the peak of each route's integrand
                eta = index + np.sum(C * v[self.group], axis=1)
                h = 1e-3
                f = [self.rows((eta + s)[:, None], r)[:, 0] for s in (-h, 0, h)]
                first, second = (f[2] - f[0]) / (2 * h), (f[2] - 2 * f[1] + f[0]) / h ** 2
                N = np.eye(d) - self.totals(second[:, None, None] * C[:, :, None] * C[:, None, :])
                step = np.linalg.solve(N, (self.totals(first[:, None] * C) - v)[:, :, None])[:, :, 0]
                step *= np.minimum(1, 2 / np.maximum(np.abs(step).max(axis=1, keepdims=True), 1e-300))
                v = v + step
                if np.abs(step).max() < 1e-6:
                    break
            K = np.transpose(np.linalg.inv(np.linalg.cholesky(N)), (0, 2, 1))
            x, w = np.polynomial.hermite.hermgauss(count or {1: 45, 2: 38, 3: 19}[d])
            grid = np.stack([a.ravel() for a in np.meshgrid(*[x] * d, indexing="ij")])
            log_w = sum(a.ravel() for a in np.meshgrid(*[np.log(w) + x ** 2] * d, indexing="ij"))
            V = v[:, :, None] + np.sqrt(2) * K @ grid  # route, effect, point
            eta = index[:, None] + np.einsum("ik,ikm->im", C, V[self.group])
            T = (self.totals(self.rows(eta, r)) - np.sum(V ** 2, axis=1) / 2 - d / 2 * np.log(2 * np.pi) + log_w
                 + d / 2 * np.log(2) + np.linalg.slogdet(K)[1][:, None])
        else:
            eta = index[:, None]
            T = self.totals(self.rows(eta, r))
        value = sp.logsumexp(T, axis=1)
        share = np.exp(T - value[:, None])
        if want == "value":
            return value.sum()
        if want == "effects":
            return np.einsum("jm,jkm->jk", share, V) @ G.T
        own = share[self.group]
        by_eta, by_r = self.score(eta, r)
        first = own * by_eta
        score = [X.T @ first.sum(axis=1), [np.sum(own * a) for a in by_r]]
        if d:
            moment = np.einsum("im,ikm->ik", first, V[self.group])
            score.append([np.sum(self.X[:, random[a]] * moment[:, c]) * (G[a, a] if a == c else 1) for a, c in self.entries(d)])
        return value.sum(), np.concatenate(score)

    def fit(self, columns, random, full=False):
        """Climbs with BFGS and finishes with Newton steps, whose Hessian is the slope of the gradient."""
        d, spread = len(random), 1 / np.sqrt(np.mean(self.X ** 2, axis=0))
        if self.is_count:
            b0 = np.log(self.y.sum() / np.exp(self.offset).sum())
        else:
            b0 = np.log(self.t).mean() + 0.5 if self.is_duration else 0.0
        start = [b0 if c == 0 else 0.0 for c in columns if not (self.is_ordered and c == 0)]
        scale = [0.1 * spread[c] for c in columns if not (self.is_ordered and c == 0)]
        if self.is_ordered:
            share = np.array([np.mean(self.grade <= c) for c in range(3)])
            start += list(sp.logit(share) if self.model == "orderedLogit" else sp.ndtri(share))
            scale += [0.1] * 3
        elif self.q:
            start, scale = start + [0.0], scale + [0.1]
        for a, c in self.entries(d):
            start.append(np.log(0.5 * spread[random[a]]) if a == c else 0.0)
            scale.append(0.2 if a == c else 0.1 * spread[random[a]])
        start, scale = np.array(start), np.array(scale)

        # The derivatives of the rows, checked by differences.
        eta, r = np.linspace(-1, 1.5, self.n)[:, None] + b0 * self.is_duration, np.array([-1.0, 0.2, 1.1] if self.is_ordered else [0.3] * self.q)
        by_eta, by_r = self.score(eta, r)
        assert np.abs(by_eta - slope(lambda h: self.rows(eta + h, r), 0.02)).max() < 1e-7
        assert all(np.abs(a - slope(lambda h: self.rows(eta, r + h * np.eye(self.q)[j]), 0.02)).max() < 1e-7 for j, a in enumerate(by_r))
        few = {0: 0, 1: 21, 2: 15, 3: 9}[d]

        def down(u):
            value, score = self.likelihood(start + u * scale, columns, random, few)
            return -value, -score * scale
        best = scipy.optimize.minimize(down, np.zeros(len(start)), jac=True, method="BFGS", options={"gtol": 1e-5, "maxiter": 400})
        p = start + best.x * scale

        def hessian(p, s, exact):
            def change(f):
                return slope(f, 0.05) if exact else (f(0.01) - f(-0.01)) / 0.02
            H = np.array([change(lambda h: self.likelihood(p + h * s * np.eye(len(p))[j], columns, random, None if exact else few)[1]) / s[j]
                          for j in range(len(p))])
            return (H + H.T) / 2
        se = np.sqrt(np.diag(best.hess_inv)) * scale
        V = np.linalg.inv(-hessian(p, se, False))
        se = np.sqrt(np.diag(V))
        for _ in range(4):  # a slightly rough Hessian only slows the steps down
            p = p + V @ self.likelihood(p, columns, random)[1]
        value, score = self.likelihood(p, columns, random)
        assert np.abs(score * se).max() < 1e-7, "the climb has not ended"
        if d:
            finer = self.likelihood(p, columns, random, {1: 60, 2: 50, 3: 25}[d], "value")
            assert abs(finer - value) < 2e-8, f"the quadrature has not converged: {finer - value}"
        return p, (np.linalg.inv(-hessian(p, se, True)) if full else None), value


def upper_tail(x, df):
    """P(chi2 > x). SciPy returns 0 below about 1e-308, so smaller ones use the finite sum for whole degrees of freedom."""
    p = st.chi2.sf(x, df)
    if p > 1e-290 or not np.isfinite(x):
        return p
    # Abramowitz & Stegun (1972), 26.4.4 and 26.4.5, in logarithms.
    half = df % 2 / 2
    terms = [-x / 2 + k * np.log(x / 2) - sp.gammaln(k + 1) for k in np.arange(half, df / 2)]
    if half:
        terms.append(np.log(2) + st.norm.logsf(np.sqrt(x)))
    return np.exp(sp.logsumexp(terms))


def mixture(statistic, others, effects):
    """The p-value when `others` parameters and the variances of `effects` random effects are removed."""
    if effects == 1:
        return ((upper_tail(statistic, others) if others else 0) + upper_tail(statistic, others + 1)) / 2
    return upper_tail(statistic, others + effects)


def report(folder, name, model, slopes, intercept, correlated, maker=Model):
    lines = []

    def out(key, value):
        lines.append(f"{name}.{key},{float(value):.17g}")
    m = maker(folder, model, slopes, intercept, correlated)
    everything, random, d = list(range(m.X.shape[1])), m.random, len(m.random)
    p, V, value = m.fit(everything, random, full=True)
    se, first = np.sqrt(np.diag(V)), 1 if m.is_ordered else 0
    kinds = m.entries(d)

    def compare(columns, kept):
        """The likelihood ratio against the model with these columns and random effects, and its p-value."""
        g = 2 * (value - m.fit(columns, kept)[2])
        gone = d - len(kept)
        covariances = len(kinds) - len(m.entries(len(kept))) - gone
        return g, mixture(g, len(everything) - len(columns) + covariances, gone)

    def delta(f):
        J = np.array([slope(lambda h: np.asarray(f(p + h * s * np.eye(len(p))[j])), 0.05) / s for j, s in enumerate(se)]).T
        return np.sqrt(np.diag(np.atleast_2d(J) @ V @ np.atleast_2d(J).T))
    null, null_p = compare([0], [j for j in random if j == 0])
    for key, number in (("n", m.n), ("loglik", value), ("loglik.null", value - null / 2), ("aic", 2 * len(p) - 2 * value),
                        ("bic", np.log(m.n) * len(p) - 2 * value), ("overall.stat", null), ("overall.p", null_p)):
        out(key, number)
    for label, b, s in zip(m.labels[first:], p, se):
        for key, number in (("coef", b), ("se", s), ("stat", b / s), ("p", 2 * st.norm.sf(abs(b / s))), ("lower", b - CRIT * s), ("upper", b + CRIT * s)):
            out(f"{key}[{label}]", number)
    R, det = np.corrcoef(m.X[:, 1:], rowvar=False), np.linalg.det
    for v, own in m.blocks.items():
        g, pv = compare([j for j in everything if j not in own], [j for j in random if j not in own])
        out(f"test.stat[{v}]", g)
        out(f"test.p[{v}]", pv)
        o = [j - 1 for j in own]
        rest = [j for j in range(R.shape[0]) if j not in o]
        out(f"vif[{v}]", (det(R[np.ix_(o, o)]) * det(R[np.ix_(rest, rest)]) / det(R)) ** (1 / len(o)))
        if v in slopes:
            g, pv = compare(everything, [j for j in random if j not in own])
            out(f"slope.stat[{v}]", g)
            out(f"slope.p[{v}]", pv)

    # Other parameters
    def put(kind, middle, s, change=lambda x: x, by=lambda x: 1):
        out(f"extra[{kind}]", change(middle))
        out(f"extra.se[{kind}]", abs(by(middle)) * s)
        out(f"extra.lower[{kind}]", change(middle - CRIT * s))
        out(f"extra.upper[{kind}]", change(middle + CRIT * s))
    k = len(everything) - first
    if m.is_ordered:
        for c in range(3):
            put(f"{COMFORT[c]}|{COMFORT[c + 1]}", p[k + c], se[k + c])
    elif m.q:
        kind = {"negativeBinomial": "overdispersion", "negativeBinomialLindley": "overdispersion", "weibull": "weibullShape"}.get(model, "durationScale")
        put(kind, -p[k] if kind == "durationScale" else p[k], se[k], np.exp, np.exp)

    def sigma(p):
        G = m.split(p, d)[2]
        return G @ G.T
    labels = ["intercept" if j == 0 else m.labels[j] for j in random]
    for a in range(d):
        def log_sd(p):
            return np.log(sigma(p)[a, a]) / 2
        put("groupDeviation" if random[a] == 0 else f"sd {labels[a]}", log_sd(p), delta(lambda p: [log_sd(p)])[0], np.exp, np.exp)
    if correlated:
        for b in range(d):
            for a in range(b):
                def z(p):
                    s = sigma(p)
                    return np.arctanh(s[a, b] / np.sqrt(s[a, a] * s[b, b]))
                put(f"cor {labels[a]};{labels[b]}", z(p), delta(lambda p: [z(p)])[0], np.tanh, lambda x: 1 / np.cosh(x) ** 2)
    g, pv = compare(everything, [])
    out("extra.stat", g)
    out("extra.p", pv)
    effects = m.likelihood(p, everything, random, want="effects")
    for a, j in enumerate(random):
        mean = 0 if j == 0 else p[j - first]
        if j:
            out(f"slope.positive[{labels[a]}]", st.norm.cdf(mean / np.sqrt(sigma(p)[a, a])))
        for i in range(5):
            out(f"group[{m.names[i]}]" if j == 0 else f"slope.group[{labels[a]};{m.names[i]}]", mean + effects[i, a])

    # Averages over all routes: the index of a row is normal between them.
    nodes, weights = np.polynomial.hermite_e.hermegauss(150)
    weights = weights / weights.sum()

    def over(f, p, X, shift=0.0):
        b, _, G = m.split(p, d)
        eta = (X[:, 1:] if m.is_ordered else X) @ b + shift
        s = np.linalg.norm(X[:, random] @ G, axis=1)
        return f(eta[:, None] + s[:, None] * nodes) @ weights

    def survival(u, p, X):
        r = m.split(p, d)[1]
        return over(lambda e: np.exp(m.log_survival((np.exp(r[0]) if m.q else 1) * (u - e))), p, X)

    def mean(p, X, shift=0.0):
        """One column for each category, or a single one."""
        if m.is_ordered:
            cuts = m.split(p, d)[1]
            below = [over(lambda e: m.F(c - e), p, X) for c in cuts]
            return np.diff(np.column_stack([np.zeros(len(X)), *below, np.ones(len(X))]), axis=1)
        return over(m.F if m.is_binary else np.exp, p, X, shift)[:, None]

    if not m.is_duration:
        def average_effects(p):
            values = []
            for v, own in m.blocks.items():
                for j in own:
                    e = np.eye(m.X.shape[1])[j]
                    if v in m.references:
                        off = m.X.copy()
                        off[:, own] = 0
                        values.append(np.mean(mean(p, off + e, m.offset) - mean(p, off, m.offset), axis=0))
                    else:
                        values.append(slope(lambda h: np.mean(mean(p, m.X + h * e, m.offset), axis=0), 0.05))
            return np.concatenate(values)
        keys = [f"{c}:{label}" if c else label for label in m.labels[1:] for c in (COMFORT if m.is_ordered else [""])]
        for key, a, s in zip(keys, average_effects(p), delta(average_effects)):
            out(f"ame[{key}]", a)
            out(f"ame.se[{key}]", s)
    if m.is_binary:
        fitted, yes = mean(p, m.X)[:, 0], m.sign > 0
        ranks = st.rankdata(np.round(fitted, 11))
        out("auc", (ranks[yes].sum() - yes.sum() * (yes.sum() + 1) / 2) / (yes.sum() * (~yes).sum()))
        quantile = sp.logit if model == "logit" else sp.ndtri
        forward, middle = m.F, lambda p: quantile(mean(p, m.x)[0, 0])
    elif m.is_count:
        for count in range(4):
            out(f"count.share[{count}]", np.mean(over(lambda e: np.exp(m.log_count(float(count), e, m.split(p, d)[1])), p, m.X, m.offset)))
        forward, middle = np.exp, lambda p: np.log(2 * mean(p, m.x)[0, 0])
    elif m.is_ordered:
        out("share.correct", np.mean(mean(p, m.X).argmax(axis=1) == m.grade))
        for c, (a, s) in enumerate(zip(mean(p, m.x)[0], delta(lambda p: mean(p, m.x)[0]))):
            out(f"predict[{COMFORT[c]}]", a)
            out(f"predict.lower[{COMFORT[c]}]", a - CRIT * s)
            out(f"predict.upper[{COMFORT[c]}]", a + CRIT * s)
        return lines
    else:
        def middle(p):
            centre = (m.x @ m.split(p, d)[0])[0]
            return scipy.optimize.brentq(lambda u: survival(u, p, m.x)[0] - 0.5, centre - 5, centre + 5, xtol=1e-14, rtol=1e-15)
        forward, drawn = np.exp, np.unique(m.t[m.ended])  # the app draws its curve at no more than 200 of these
        if len(drawn) > 200:
            drawn = drawn[np.arange(200) * (len(drawn) - 1) // 199]
        for limit in (10, 30, 60):
            times = np.unique(m.t[m.ended & (m.t <= limit)])
            out(f"km[{limit}]", np.prod([1 - np.sum(m.ended & (m.t == a)) / np.sum(m.t >= a) for a in times]))
            out(f"survival[{limit}]", np.mean(survival(np.log(drawn[drawn <= limit][-1]), p, m.X)))
    s = delta(lambda p: [middle(p)])[0]
    for key, z in (("predict", 0), ("predict.lower", -CRIT), ("predict.upper", CRIT)):
        out(key, forward(middle(p) + z * s))
    return lines


def run(case):
    return report(sys.argv[1], *case)


if __name__ == "__main__":
    chosen = [c for c in CASES if len(sys.argv) < 3 or c[0] in sys.argv[2:]]
    with ProcessPoolExecutor(max(2, os.cpu_count() - 4)) as pool:
        for lines in pool.map(run, chosen):
            print("\n".join(lines))
