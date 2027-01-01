"""Reference results from Python for models with random parameters (Docs/Maths.md, section 5). Prints key,value pairs.

The draws are those of SciPy's Halton sequence, which must be the ones of the app. Everything is a plain sum over them,
with every draw of every row held in memory. The rows of the models are those of validate_slopes.py.
Correlated coefficients (section 6) have the entries of a Cholesky factor in place of each log standard deviation, here with
the diagonal itself and not its logarithm as in the app and in R.
Usage: validate_random.py <data folder> [correlated | names of models]
"""
import csv
import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.optimize
import scipy.special as sp
import scipy.stats as st

from validate_slopes import COMFORT, CRIT, Model, mixture, slope

FAMILIES = ("logit", "probit", "poisson", "negativeBinomial", "poissonLindley", "orderedLogit", "orderedProbit", "exponential",
            "weibull", "logNormal", "logLogistic")
DATA = {
    "routes": dict(vars=["traffic_thousands", "curvature", "surface", "median"], refs={"surface": "Good", "median": "No"},
                   at={"traffic_thousands": 12, "curvature": 3, "surface": "Poor", "median": "Yes"}, panel="route",
                   binary="speeding", count="crashes", exposure="length_km", time="clearance_min", ended="cleared"),
    "trips": dict(vars=["curvature", "grade", "visibility", "weather"], refs={"weather": "Clear"},
                  at={"curvature": 3, "grade": -1.5, "visibility": 2, "weather": "Fog"}, panel=None,
                  binary="braked", count="warnings", exposure="hours", time="minutes", ended="arrived")}
# Name, data, model, distribution of each random coefficient.
CASES = [(f"{m}.routes", "routes", m, {"Constant": "normal", "curvature": "normal"}) for m in FAMILIES if m != "poisson"] + [
    ("poisson.drivers", "drivers", "poisson", {"Constant": "normal", "curvature": "normal"})] + [
    (f"{m}.trips", "trips", m, {"curvature": "normal", "grade": "normal"}) for m in FAMILIES] + [
    ("orderedLogit.routes.category", "routes", "orderedLogit", {"surface": "normal"}),
    ("weibull.routes.bounded", "routes", "weibull", {"Constant": "uniform", "curvature": "triangular"}),
    ("logit.trips.bounded", "trips", "logit", {"curvature": "uniform", "grade": "triangular"}),
    ("logit.trips.lognormal", "trips", "logit", {"curvature": "positive", "visibility": "negative"}),
    ("poisson.trips.lognormal", "trips", "poisson", {"curvature": "positive", "grade": "normal"}),
    ("poisson.trips.negative", "trips", "poisson", {"visibility": "negative", "grade": "normal"}),
    ("logNormal.trips.three", "trips", "logNormal", {"curvature": "triangular", "grade": "uniform", "visibility": "negative"})]
BOTH = {"Constant": "normal", "curvature": "normal"}
CORRELATED = [(f"{m}.routes.correlated", "routes", m, BOTH, True) for m in FAMILIES if m != "poisson"] + [
    ("poisson.drivers.correlated", "drivers", "poisson", BOTH, True),
    ("negativeBinomial.trips.correlated", "trips", "negativeBinomial", {"curvature": "normal", "grade": "normal"}, True),
    ("logit.trips.correlated", "trips", "logit", {"curvature": "positive", "visibility": "negative"}, True),
    ("poisson.trips.correlated", "trips", "poisson", {"grade": "normal", "visibility": "negative"}, True),
    ("weibull.routes.correlated.three", "routes", "weibull", {"Constant": "normal", "traffic_thousands": "normal", "curvature": "normal"}, True),
    ("logNormal.routes.correlated.uniform", "routes", "logNormal", {"Constant": "normal", "traffic_thousands": "uniform", "curvature": "normal"}, True),
    ("logLogistic.routes.correlated.category", "routes", "logLogistic", {"curvature": "normal", "surface": "normal"}, True)]
DRAWS = 500
DATA["drivers"] = {**DATA["trips"], "file": "trips", "panel": "driver", "count": "alerts"}


class Simulated(Model):
    steps, log_weight = 300, 0.0  # placed.py changes them
    unit = 1.0  # the size of the outcome, for the steps of a linear model

    def __init__(self, folder, data, model, random, correlated=False):
        d = DATA[data]
        with open(os.path.join(folder, d.get("file", data) + ".csv")) as f:
            table = [r for r in csv.DictReader(f) if "NA" not in r.values()]
        column = lambda v: np.array([r[v] for r in table])
        self.model, self.n = model, len(table)
        self.is_binary = model in ("logit", "probit")
        self.is_count = model in ("poisson", "negativeBinomial", "poissonLindley")
        self.is_ordered = model in ("orderedLogit", "orderedProbit")
        self.is_duration = not (self.is_binary or self.is_count or self.is_ordered)
        self.q = {"negativeBinomial": 1, "orderedLogit": 3, "orderedProbit": 3, "weibull": 1, "logNormal": 1, "logLogistic": 1}.get(model, 0)
        self.group = np.unique(column(d["panel"]), return_inverse=True)[1] if d["panel"] else np.arange(self.n)
        self.units = self.group.max() + 1
        self.y = column("stops" if data == "trips" and model == "poisson" else d["count"]).astype(float)
        self.sign = np.where(column(d["binary"]) == "Yes", 1.0, -1.0)
        if "comfort" in table[0]:
            self.grade = np.array([COMFORT.index(c) for c in column("comfort")])
        self.t, self.ended = column(d["time"]).astype(float), column(d["ended"]) == "Yes"
        self.offset = np.log(column(d["exposure"]).astype(float)) if self.is_count else np.zeros(self.n)
        X, self.labels, self.blocks, x = [np.ones(self.n)], ["Constant"], {}, [1.0]
        for v in d["vars"]:
            self.blocks[v] = []
            for level in sorted(set(column(v)) - {d["refs"][v]}) if v in d["refs"] else [None]:
                self.blocks[v].append(len(X))
                X.append(column(v).astype(float) if level is None else (column(v) == level).astype(float))
                self.labels.append(v if level is None else f"{v}={level}")
                x.append(d["at"][v] if level is None else float(d["at"][v] == level))
        self.refs, self.X, self.x = d["refs"], np.column_stack(X), np.array(x)[None, :]
        self.F, self.log_F = (sp.expit, sp.log_expit) if model in ("logit", "orderedLogit") else (sp.ndtr, sp.log_ndtr)
        # One entry for each random coefficient, in the order of the columns: that sets its prime number.
        blocks = {"Constant": [0], **self.blocks}
        self.kind = {j: k for v, own in blocks.items() if v in random for j in own for k in [random[v]]}
        self.random = sorted(self.kind)
        self.tied = [j for j in self.random if correlated and self.kind[j] not in ("uniform", "triangular")]
        sequence = st.qmc.Halton(len(self.random), scramble=False)
        sequence.fast_forward(101)
        uniform = sequence.random(self.units * DRAWS).reshape(self.units, DRAWS, -1)
        self.w = {j: self.shape(self.kind[j], uniform[:, :, k]) for k, j in enumerate(self.random)}  # units by draws

    @staticmethod
    def shape(kind, u):
        if kind == "uniform":
            return st.uniform(-np.sqrt(3), 2 * np.sqrt(3)).ppf(u)
        if kind == "triangular":
            return st.triang(0.5, -np.sqrt(6), 2 * np.sqrt(6)).ppf(u)
        return st.norm.ppf(u)

    # Parameters: coefficients of `columns`, extra parameters, then log σ for each of `random`, or if some of them are correlated
    # the entries of the Cholesky factor.

    def entries(self, random):
        return [(j, l) for a, j in enumerate(random) for l in random[:a + 1] if l == j or (j in self.tied and l in self.tied)]

    def is_tied(self, random):
        return sum(j in self.tied for j in random) > 1

    def factor(self, spreads, random):
        G = {(j, j): s for j, s in zip(random, np.exp(spreads[:len(random)]))}
        return G if len(spreads) == len(random) else dict(zip(self.entries(random), spreads))

    def sigma(self, spreads, j):
        return np.sqrt(sum(g ** 2 for (a, _), g in self.factor(spreads, self.random).items() if a == j))

    def parts(self, p, columns, random):
        used = [c for c in columns if c > 0] if self.is_ordered else list(columns)
        k = len(used)
        return used, p[:k], p[k:k + self.q], p[k + self.q:]

    def betas(self, p, columns, random, units=None):
        """The coefficient of each column, a number or a table of units by draws, and its derivatives by parameter."""
        used, b, _, spreads = self.parts(p, columns, random)
        G, is_log = self.factor(spreads, random), len(spreads) == len(random)
        w = {j: self.w[j] if units is None else self.w[j][units] for j in random}
        result = {}
        for j in used + [j for j in random if j not in used]:
            mean, at = (b[used.index(j)], used.index(j)) if j in used else (0.0, None)
            if j not in random:
                result[j] = (mean, [(at, 1.0)])
                continue
            by = [(len(b) + self.q + a, w[l] * (g if is_log else 1)) for a, ((k, l), g) in enumerate(G.items()) if k == j]
            step = sum(g * w[l] for (k, l), g in G.items() if k == j)
            if self.kind[j] in ("positive", "negative"):
                beta = (1 if self.kind[j] == "positive" else -1) * np.exp(mean + step)
                result[j] = (beta, [(at, beta)] + [(a, d * beta) for a, d in by])
            else:
                result[j] = (mean + step, ([(at, 1.0)] if at is not None else []) + by)
        return result

    def index(self, X, betas, shift):
        eta = np.broadcast_to(np.asarray(shift, float).reshape(-1, 1), (len(X), DRAWS)).copy()
        for j, (beta, _) in betas.items():
            eta += X[:, [j]] * (beta)
        return eta

    def likelihood(self, p, columns, random, want="score"):
        betas, r = self.betas(p, columns, random, self.group), self.parts(p, columns, random)[2]
        eta = self.index(self.X, betas, self.offset)
        rows, totals = self.rows(eta, r), np.zeros((self.units, DRAWS)) + self.log_weight
        np.add.at(totals, self.group, rows)
        value = sp.logsumexp(totals, axis=1, keepdims=True)
        if want == "value":
            return value.sum() - self.units * np.log(DRAWS)
        share = np.exp(totals - value)[self.group]
        by_eta, by_r = self.score(eta, r)
        first, score = share * by_eta, np.zeros(len(p))
        for j, (_, slopes) in betas.items():
            for at, factor in slopes:
                score[at] += np.sum(self.X[:, [j]] * first * factor)
        k = len(self.parts(p, columns, random)[1])
        for j, a in enumerate(by_r):
            score[k + j] = np.sum(share * a)
        return value.sum() - self.units * np.log(DRAWS), score

    def hessian(self, p, columns, random, s):
        H = np.array([slope(lambda h: self.likelihood(p + h * s * np.eye(len(p))[j], columns, random)[1], 0.05) / s[j] for j in range(len(p))])
        return (H + H.T) / 2

    def other_correlations(self, p, columns, random, size, unit):
        """The same standard deviations with correlations of 0.4, 0.8 and 0.95, or 0.6 if there are many, in every pattern of signs."""
        tied, entries, at = [j for j in random if j in self.tied], self.entries(random), len(p) - len(self.entries(random))
        G = self.factor(p[at:], random)
        D = {j: np.sqrt(sum(g ** 2 for (k, _), g in G.items() if k == j)) for j in random}
        signed = [self.kind[j] in ("positive", "negative") for j in random]
        D = {j: d if d > 0.01 * (s or size[j] * unit) else 0.3 * (s or size[j] * unit) for (j, d), s in zip(D.items(), signed)}
        for r in (0.4, 0.8, 0.95) if len(tied) < 4 else (0.6,):
            for signs in itertools.product([1, -1], repeat=len(tied) - 1):
                s = np.array([1, *signs]) * np.sqrt(r)
                L = np.linalg.cholesky(np.outer(s, s) + (1 - r) * np.eye(len(tied)))
                yield np.concatenate([p[:at], [D[j] * (L[tied.index(j), tied.index(l)] if j in tied else 1.0) for j, l in entries]])

    def climb(self, columns, random, start, fixed=None):
        size = self.unit / np.sqrt(np.mean(self.X ** 2, axis=0))
        used = self.parts(np.zeros(len(start)), columns, random)[0]
        log_scale = [0.2 if self.kind.get(j) in ("positive", "negative") and j in random else 0.1 * size[j] for j in used]
        scale = np.array(log_scale + [0.1] * self.q + [0.2] * len(random))
        if len(start) > len(scale):
            unit = {j: np.sqrt(sum(g ** 2 for (k, _), g in self.factor(self.parts(start, columns, random)[3], random).items() if k == j)) for j in random}
            scale = np.concatenate([scale[:len(used) + self.q], [0.2 * unit[j] for j, _ in self.entries(random)]])

        # With a finite number of draws the sign of a diagonal entry of the factor matters, and the model has positive ones.
        diagonal = [len(used) + self.q + a for a, (j, l) in enumerate(self.entries(random)) if j == l] if self.is_tied(random) and len(start) == len(used) + self.q + len(self.entries(random)) and len(self.entries(random)) > len(random) else []

        def down(u):
            if any(start[a] + u[a] * scale[a] <= 0 for a in diagonal if a != fixed):
                return 1e10, np.zeros(len(u))
            with np.errstate(all="ignore"):
                value, score = self.likelihood(start + u * scale, columns, random)
            if fixed is not None:
                score = np.where(np.arange(len(score)) == fixed, 0, score)
            return (-value, -score * scale) if np.isfinite(value) and np.all(np.isfinite(score)) else (1e10, np.zeros(len(u)))
        best = scipy.optimize.minimize(down, np.zeros(len(start)), jac=True, method="BFGS", options={"gtol": 1e-4, "maxiter": self.steps})
        return start + best.x * scale, np.sqrt(np.diag(best.hess_inv)) * scale, -best.fun

    def best(self, columns, random, apart=False):
        """The parameters and value of the best fit; without parameters if it is one with fewer random coefficients."""
        apart = apart or not self.is_tied(random)
        key = (tuple(columns), tuple(random), apart)
        if key in self.known:
            return self.known[key]
        size = 1 / np.sqrt(np.mean(self.X ** 2, axis=0))
        used = [c for c in columns if c > 0] if self.is_ordered else list(columns)
        starts, simpler = [], -np.inf
        if random:
            simpler = max(self.best(columns, [j for j in random if j != k])[1] for k in random)
            plain = self.best(columns, [])[0]
            for spread in (0.5, 0.15):
                p = plain.copy()
                for j in random:
                    if self.kind[j] in ("positive", "negative"):
                        b = p[used.index(j)] * (1 if self.kind[j] == "positive" else -1)
                        p[used.index(j)] = np.log(b if b > 0 else 0.1 * size[j])
                unit = np.exp(-plain[len(used)]) if self.is_duration and self.q else 1
                starts.append(np.concatenate([p, [np.log(spread * (1 if self.kind[j] in ("positive", "negative") else size[j] * unit)) for j in random]]))
            if not apart:
                simple, floor = self.best(columns, random, True)
                simpler = max(simpler, floor)
                diagonal = [j == l for j, l in self.entries(random)]

                def widen(p):
                    spreads = np.zeros(len(diagonal))
                    spreads[diagonal] = np.exp(p[len(p) - len(random):])
                    return np.concatenate([p[:len(p) - len(random)], spreads])
                starts = [widen(p) for p in ([] if simple is None else [simple]) + starts]
        else:
            b0 = np.log(self.t).mean() + 0.5 if self.is_duration else np.log(self.y.sum() / np.exp(self.offset).sum()) if self.is_count else 0.0
            share = np.array([np.mean(self.grade <= c) for c in range(3)])
            r = (sp.logit(share) if self.model == "orderedLogit" else sp.ndtri(share)) if self.is_ordered else np.zeros(self.q)
            starts.append(np.concatenate([[b0 if c == 0 else 0.0 for c in used], r]))
        ends = [self.climb(columns, random, start) for start in starts]
        if random and not apart:
            # Data often say little about a correlation, so several are tried from the best place.
            top = max(ends, key=lambda a: a[2])[0]
            ends += [self.climb(columns, random, start) for start in self.other_correlations(top, columns, random, size, unit)]
            at = len(top) - len(diagonal)
            for a in np.flatnonzero(diagonal) + at:
                # The best fit can have a diagonal entry of exactly zero.
                best = max(ends, key=lambda e: e[2])[0].copy()
                best[a] = 0
                ends.append(self.climb(columns, random, best, fixed=a))
        p, se, value = max(ends, key=lambda a: a[2])
        diagonals = np.exp(p[len(p) - len(random):]) if apart else np.abs(p[len(p) - len(diagonal):][diagonal])
        lost = value < simpler or any(diagonals[a] < 1e-3 * (1 if self.kind[j] in ("positive", "negative") else size[j])
                                      for a, j in enumerate(random))
        if lost:
            self.known[key] = None, max(simpler, value)
            return self.known[key]
        V = None
        for _ in range(12):
            if V is None:
                V = np.linalg.inv(-self.hessian(p, columns, random, np.minimum(se, 0.3)))
            value, score = self.likelihood(p, columns, random)
            now = np.sqrt(np.abs(np.diag(V)))
            if np.abs(score * now).max() < 1e-9:
                break
            p = p + V @ score
            if np.abs(V @ score / now).max() > 1e-3:
                V = None
        assert np.abs(score * now).max() < 1e-8, "the climb has not ended"
        assert value >= simpler - 1e-7
        self.known[key] = p, value
        return self.known[key]


def report(folder, name, data, model, distributions, correlated=False, maker=Simulated):
    lines = []

    def out(key, value):
        lines.append(f"{name}.{key},{float(value):.17g}")
    m = maker(folder, data, model, distributions, correlated)
    m.known = {}
    everything, random, d, first = list(range(m.X.shape[1])), m.random, len(m.random), 1 if m.is_ordered else 0
    signed = lambda j: m.kind.get(j) in ("positive", "negative")
    p, value = m.best(everything, random)
    entries, k = m.entries(random), len(everything) - first
    steps = np.full(len(p), 0.02)
    if m.is_tied(random):
        steps[k + m.q:] = [0.02 * m.sigma(p[k + m.q:], j) for j, _ in entries]
    start = np.sqrt(np.diag(np.linalg.inv(-m.hessian(p, everything, random, steps))))
    # Steps well below a standard error: with a lognormal coefficient the likelihood of a single draw turns very sharply.
    V = np.linalg.inv(-m.hessian(p, everything, random, 0.03 * start))
    se = np.sqrt(np.diag(V))

    def compare(columns, kept):
        g = 2 * (value - m.best(columns, kept)[1])
        gone = [j for j in random if j not in kept]
        known = not any(signed(j) and j not in columns for j in gone)
        return g, mixture(g, len(everything) - len(columns) + len(entries) - len(random) - len(m.entries(kept)) + len(kept), len(gone)) if known else None

    def test(kind, label, result):
        out(f"{kind}.stat{label}", result[0])
        if result[1] is not None:
            out(f"{kind}.p{label}", result[1])

    def delta(f):
        J = np.array([slope(lambda h: np.atleast_1d(f(p + h * s * np.eye(len(p))[j])), 0.05) / s for j, s in enumerate(0.1 * se)]).T
        return np.sqrt(np.diag(J @ V @ J.T))
    null = compare([0], [j for j in random if j == 0])
    for key, number in (("n", m.n), ("loglik", value), ("loglik.null", value - null[0] / 2), ("aic", 2 * len(p) - 2 * value),
                        ("bic", np.log(m.n) * len(p) - 2 * value)):
        out(key, number)
    test("overall", "", null)

    # The mean and standard deviation of each random coefficient, from SciPy's own distributions.
    def population(j, p):
        mean, s = p[j - first] if j >= first else 0.0, m.sigma(p[k + m.q:], j)
        r3, r6 = np.sqrt(3) * s, np.sqrt(6) * s
        return {"normal": lambda: st.norm(mean, s), "uniform": lambda: st.uniform(mean - r3, 2 * r3),
                "triangular": lambda: st.triang(0.5, mean - r6, 2 * r6)}.get(m.kind[j], lambda: st.lognorm(s, scale=np.exp(mean)))()
    for j in everything[first:]:
        b, s, label = p[j - first], se[j - first], m.labels[j]
        if signed(j):
            sign, mean = 1 if m.kind[j] == "positive" else -1, population(j, p).mean()
            s = delta(lambda p: np.log(population(j, p).mean()))[0]
            for key, number in (("coef", sign * mean), ("se", mean * s), ("lower", min(sign * mean * np.exp(z * s) for z in (-CRIT, CRIT))),
                                ("upper", max(sign * mean * np.exp(z * s) for z in (-CRIT, CRIT)))):
                out(f"{key}[{label}]", number)
            continue
        for key, number in (("coef", b), ("se", s), ("stat", b / s), ("p", 2 * st.norm.sf(abs(b / s))), ("lower", b - CRIT * s), ("upper", b + CRIT * s)):
            out(f"{key}[{label}]", number)
    R, det = np.corrcoef(m.X[:, 1:], rowvar=False), np.linalg.det
    for v, own in m.blocks.items():
        test("test", f"[{v}]", compare([j for j in everything if j not in own], [j for j in random if j not in own]))
        o = [j - 1 for j in own]
        rest = [j for j in range(R.shape[0]) if j not in o]
        out(f"vif[{v}]", (det(R[np.ix_(o, o)]) * det(R[np.ix_(rest, rest)]) / det(R)) ** (1 / len(o)))
        if v in distributions:
            test("slope", f"[{v}]", compare(everything, [j for j in random if j not in own]))
    if 0 in random:
        test("slope", "[Constant]", compare(everything, random[1:]))
    test("extra", "", compare(everything, []))

    def put(kind, middle, s, change=lambda x: x, by=lambda x: 1):
        out(f"extra[{kind}]", change(middle))
        out(f"extra.se[{kind}]", abs(by(middle)) * s)
        out(f"extra.lower[{kind}]", change(middle - CRIT * s))
        out(f"extra.upper[{kind}]", change(middle + CRIT * s))
    if m.is_ordered:
        for c in range(3):
            put(f"{COMFORT[c]}|{COMFORT[c + 1]}", p[k + c], se[k + c])
    elif m.q:
        kind = {"negativeBinomial": "overdispersion", "weibull": "weibullShape", "linear": "errorDeviation"}.get(model, "durationScale")
        put(kind, -p[k] if kind in ("durationScale", "errorDeviation") else p[k], se[k], np.exp, np.exp)
    for a, j in enumerate(random):
        label, sign = m.labels[j], -1 if m.kind[j] == "negative" else 1
        put(f"sd {label}", np.log(population(j, p).std()), delta(lambda p: np.log(population(j, p).std()))[0], np.exp, np.exp)
        if signed(j):
            put(f"log mean {label}", p[j - first], se[j - first])
            put(f"log sd {label}", np.log(m.sigma(p[k + m.q:], j)), delta(lambda p: np.log(m.sigma(p[k + m.q:], j)))[0], np.exp, np.exp)
        out(f"random.mean[{label}]", sign * population(j, p).mean())
        out(f"random.sd[{label}]", population(j, p).std())
        out(f"random.positive[{label}]", population(j, p).sf(0) if sign > 0 else 0)

    if m.is_tied(random):
        g = 2 * (value - m.best(everything, random, True)[1])
        out("correlation.stat", g)
        out("correlation.p", st.chi2.sf(g, len(entries) - len(random)))

        def moments(j, l, p):
            """The correlation of two coefficients, from the means of the coefficients and of their product, and of the normal terms."""
            G, mean = m.factor(p[k + m.q:], random), [p[a - first] if a >= first else 0.0 for a in (j, l)]
            S = np.array([[sum(G.get((a, c), 0) * G.get((b, c), 0) for c in random) for b in (j, l)] for a in (j, l)])
            rho, side = S[0, 1] / np.sqrt(S[0, 0] * S[1, 1]), [signed(j), signed(l)]
            if side[0] and side[1]:
                product = np.exp(sum(mean) + S.sum() / 2)
            elif side[0] or side[1]:
                a, b = (0, 1) if side[0] else (1, 0)  # E[x exp(y)] = (E x + Cov(x, y)) E exp(y)
                product = (mean[b] + S[0, 1]) * np.exp(mean[a] + S[a, a] / 2)
            else:
                product = mean[0] * mean[1] + S[0, 1]
            own = [population(a, p) for a in (j, l)]
            sign = np.prod([-1 if m.kind[a] == "negative" else 1 for a in (j, l)])
            return sign * (product - own[0].mean() * own[1].mean()) / (own[0].std() * own[1].std()), rho
        for a, l in enumerate(m.tied):
            for j in m.tied[:a]:
                for which, prefix in ((0, "cor "), (1, "cor log ")) if signed(j) or signed(l) else ((0, "cor "),):
                    r, s = moments(j, l, p)[which], delta(lambda p: moments(j, l, p)[which])[0]
                    label = f"[{prefix}{m.labels[j]};{m.labels[l]}]"
                    out(f"extra{label}", r)
                    out(f"extra.se{label}", s)
                    for end, z in (("lower", -CRIT), ("upper", CRIT)):
                        out(f"extra.{end}{label}", np.tanh(np.arctanh(r) + z * s / (1 - r ** 2)))

    if model == "linear":  # the mean of the outcome, from the means of the coefficients; no draws
        sign = {"negative": -1}

        def expected(p):
            return sum(m.x[0, j] * (sign.get(m.kind[j], 1) * population(j, p).mean() if j in random else p[j]) for j in everything)
        for key, z in (("predict", 0), ("predict.lower", -CRIT), ("predict.upper", CRIT)):
            out(key, expected(p) + z * delta(expected)[0])
        return lines

    # Averages over draws: the own ones of each row, or those of all units for a chosen row.
    def average(f, p, X, shift=0.0, few=None):
        betas = m.betas(p, everything, random, m.group)
        return f(m.index(X, betas, shift))[:, :few].mean(axis=1)

    def pooled(f, p, x):
        eta = 0.0
        for j, (beta, _) in m.betas(p, everything, random).items():
            eta = eta + x[0, j] * beta
        return np.mean(f(eta))

    def categories(mean, p):
        cuts = p[k:k + 3]
        below = [mean(lambda e: m.F(c - e)) for c in cuts]
        return np.diff(np.stack([0 * below[0], *below, 0 * below[0] + 1]), axis=0)
    endless = m.is_count and any(np.any(m.X[:, j] * (1 if m.kind[j] == "positive" else -1) > 0) for j in random if signed(j))
    link = m.F if m.is_binary else np.exp
    if not m.is_duration and not endless:
        def slope_in(j, p):
            """The average over rows and draws of the derivative of the mean in the variable of column j."""
            e = np.zeros(m.X.shape[1])
            e[j] = 1
            if m.is_ordered:
                return slope(lambda h: categories(lambda f: average(f, p, m.X + h * e), p).mean(axis=1), 0.02)
            return slope(lambda h: average(link, p, m.X + h * e, m.offset).mean(), 0.02)

        def step_in(j, own, p):
            off = m.X.copy()
            off[:, own] = 0
            on = off.copy()
            on[:, j] = 1
            if m.is_ordered:
                return (categories(lambda f: average(f, p, on), p) - categories(lambda f: average(f, p, off), p)).mean(axis=1)
            return (average(link, p, on, m.offset) - average(link, p, off, m.offset)).mean()
        for v, own in m.blocks.items():
            for j in own:
                f = (lambda p: step_in(j, own, p)) if v in m.refs else (lambda p: slope_in(j, p))
                for c, a, s in zip(COMFORT if m.is_ordered else [""], np.atleast_1d(f(p)), delta(f)):
                    key = f"{c}:{m.labels[j]}" if c else m.labels[j]
                    out(f"ame[{key}]", a)
                    out(f"ame.se[{key}]", s)
    few = min(DRAWS, int(np.ceil(500000 / m.n)))
    if m.is_binary:
        fitted, yes = average(m.F, p, m.X), m.sign > 0
        ranks = st.rankdata(np.round(fitted, 11))
        out("auc", (ranks[yes].sum() - yes.sum() * (yes.sum() + 1) / 2) / (yes.sum() * (~yes).sum()))
        quantile = sp.logit if model == "logit" else sp.ndtri
        forward, middle = m.F, lambda p: quantile(pooled(m.F, p, m.x))
    elif m.is_count:
        for count in range(4):
            out(f"count.share[{count}]", np.mean(average(lambda e: np.exp(m.log_count(float(count), e, p[k:])), p, m.X, m.offset, few=few)))
        if endless:
            return lines
        forward, middle = np.exp, lambda p: np.log(2 * pooled(np.exp, p, m.x))
    elif m.is_ordered:
        out("share.correct", np.mean(categories(lambda f: average(f, p, m.X), p).argmax(axis=0) == m.grade))
        chances = lambda p: categories(lambda f: np.array(pooled(f, p, m.x)), p)
        for c, (a, s) in enumerate(zip(chances(p), delta(chances))):
            out(f"predict[{COMFORT[c]}]", a)
            out(f"predict.lower[{COMFORT[c]}]", a - CRIT * s)
            out(f"predict.upper[{COMFORT[c]}]", a + CRIT * s)
        return lines
    else:
        def survival(u, p):
            return lambda e: np.exp(m.log_survival((np.exp(p[k]) if m.q else 1) * (u - e)))

        def middle(p):
            centre = np.log(np.median(m.t))
            return scipy.optimize.brentq(lambda u: pooled(survival(u, p), p, m.x) - 0.5, centre - 5, centre + 5, xtol=1e-14, rtol=1e-15)
        forward, drawn = np.exp, np.unique(m.t[m.ended])  # the app draws its curve at no more than 200 of these
        if len(drawn) > 200:
            drawn = drawn[np.arange(200) * (len(drawn) - 1) // 199]
        for limit in (10, 30, 60):
            times = np.unique(m.t[m.ended & (m.t <= limit)])
            out(f"km[{limit}]", np.prod([1 - np.sum(m.ended & (m.t == a)) / np.sum(m.t >= a) for a in times]))
            out(f"survival[{limit}]", np.mean(average(survival(np.log(drawn[drawn <= limit][-1]), p), p, m.X, few=few)))
    s = delta(middle)[0]
    for key, z in (("predict", 0), ("predict.lower", -CRIT), ("predict.upper", CRIT)):
        out(key, forward(middle(p) + z * s))
    return lines


def run(case):
    return report(sys.argv[1], *case)


if __name__ == "__main__":
    chosen = CASES if len(sys.argv) < 3 else CORRELATED if sys.argv[2] == "correlated" else [c for c in CASES + CORRELATED if c[0] in sys.argv[2:]]
    with ProcessPoolExecutor(max(2, os.cpu_count() - 4)) as pool:
        for lines in pool.map(run, chosen):
            print("\n".join(lines))
