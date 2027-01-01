"""Reference results from Python for zero-inflated counts with random parameters (Docs/Maths.md, section 16). Prints key,value pairs.

The search and the draws are those of validate_random.py and placed.py. The rows are SciPy's Poisson and negative binomial mixed with extra
zeros, whose index does not change with the draws. Marginal effects are differences of the expected count, not the formula of the app.
Usage: validate_zero_inflated_parameters.py <data folder> [names of models]
"""
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.special as sp
import scipy.stats as st

import validate_random
from placed import Placing
from validate_random import Simulated
from validate_slopes import CRIT, mixture, slope

REFERENCE, AT, MONTHS = {"plan": "Basic"}, {"age_score": 0.5, "distance_score": 1, "plan": "Plus"}, 2
BOTH, COUNT = {"Constant": "normal", "age_score": "normal"}, ["age_score", "plan"]
# Negative binomial, groups, placed draws, variables of the counts and of the extra zeros, distributions, correlated.
CASES = {
    "zip.clinics": (False, True, True, COUNT, ["distance_score"], BOTH, False),
    "zinb.clinics": (True, True, True, COUNT, ["distance_score"], BOTH, False),
    "zip.clinics.correlated": (False, True, True, COUNT, ["distance_score"], BOTH, True),
    "zinb.clinics.correlated": (True, True, True, COUNT, ["distance_score"], BOTH, True),
    "zip.clinics.bounded": (False, True, True, COUNT, ["distance_score"], {"Constant": "uniform", "age_score": "triangular", "plan": "positive"}, False),
    "zip.clinics.single": (False, False, True, COUNT, ["distance_score"], {"age_score": "normal"}, False),
    "zinb.clinics.halton": (True, True, False, COUNT, ["distance_score", "plan"], {"Constant": "normal"}, False),
    "zinb.clinics.single": (True, False, False, ["age_score", "distance_score", "plan"], ["distance_score"], {"age_score": "normal"}, False),
    "zip.clinics.plain": (False, True, False, COUNT, [], BOTH, False),
}


class Inflated(Simulated):
    is_binary = is_ordered = is_duration = False
    is_count = True
    file, outcome, exposure, panel, refs, chosen, amount = "clinic_visits.csv", "visits", "months", "clinic", REFERENCE, AT, MONTHS
    has_zeros = True

    def __init__(self, folder, case, zeros=None):
        nb, panel, _, count, own, random, correlated = case
        with open(os.path.join(folder, self.file)) as f:
            table = list(csv.DictReader(f))
        column = lambda v: np.array([r[v] for r in table])
        self.n, self.nb = len(table), nb
        self.y, self.offset = column(self.outcome).astype(float), np.log(column(self.exposure).astype(float))
        self.group = np.unique(column(self.panel), return_inverse=True)[1] if panel else np.arange(self.n)
        self.units = self.group.max() + 1
        self.grade = np.zeros(self.n)  # only for ordered models

        def matrix(variables):
            X, labels, blocks, x = [np.ones(self.n)], ["Constant"], {}, [1.0]
            for v in variables:
                blocks[v] = []
                for level in sorted(set(column(v)) - {self.refs[v]}) if v in self.refs else [None]:
                    blocks[v].append(len(X))
                    X.append(column(v).astype(float) if level is None else (column(v) == level).astype(float))
                    labels.append(v if level is None else f"{v}={level}")
                    x.append(float(self.chosen[v]) if level is None else float(self.chosen[v] == level))
            return np.column_stack(X), labels, blocks, np.array(x)[None, :]
        self.X, self.labels, self.blocks, self.x = matrix(count)
        self.T, self.zero_labels, self.zero_blocks, self.t = matrix(own if zeros is None else zeros)
        self.s = self.T.shape[1]
        self.q = self.s + nb
        blocks = {"Constant": [0], **self.blocks}
        self.kind = {j: k for v, at in blocks.items() if v in random for j in at for k in [random[v]]}
        self.random = sorted(self.kind)
        self.tied = [j for j in self.random if correlated and self.kind[j] not in ("uniform", "triangular")]
        draws = validate_random.DRAWS
        sequence = st.qmc.Halton(len(self.random), scramble=False)
        sequence.fast_forward(101)
        uniform = sequence.random(self.units * draws).reshape(self.units, draws, -1)
        self.w = {j: self.shape(self.kind[j], uniform[:, :, k]) for k, j in enumerate(self.random)}
        self.known = {}

    def counts(self, y, eta, r):
        """The log-probability of the counts themselves."""
        if self.nb:
            return sp.gammaln(y + np.exp(-r[-1])) - sp.gammaln(np.exp(-r[-1])) - sp.gammaln(y + 1) + np.exp(-r[-1]) * sp.log_expit(-eta - r[-1]) + y * sp.log_expit(eta + r[-1])
        return y * eta - np.exp(eta) - sp.gammaln(y + 1)

    def rows(self, eta, r):
        zeta, plain = (self.T @ r[:self.s])[:, None], self.counts(self.y[:, None], eta, r)
        return np.where(self.y[:, None] == 0, np.logaddexp(sp.log_expit(zeta), sp.log_expit(-zeta) + plain), sp.log_expit(-zeta) + plain)

    def share(self, g, T):
        """The chance of an extra zero."""
        return sp.expit(T @ g)

    def score(self, eta, r):
        y, zeta, m = self.y[:, None], (self.T @ r[:self.s])[:, None], np.exp(eta)
        plain = self.counts(y, eta, r)
        extra = np.where(y == 0, sp.expit(zeta - plain), 0.0)
        if self.nb:
            a = np.exp(-r[-1])
            by_eta = (y - m) * sp.expit(-eta - r[-1])
            by_r = [-(1 - extra) * a * (sp.digamma(y + a) - sp.digamma(a) + sp.log_expit(-eta - r[-1]) + (1 - (y + a) * sp.expit(-eta - r[-1]) / a))]
        else:
            by_eta, by_r = y - m, []
        by_zeta = extra - sp.expit(zeta)
        return np.where(extra < 1, (1 - extra) * by_eta, 0.0), [self.T[:, [j]] * by_zeta for j in range(self.s)] + by_r

    def best(self, columns, random, apart=False):
        """With draws that are not placed there are often several peaks, so the search also starts from few extra zeros and other spreads."""
        key = (tuple(columns), tuple(random), apart or not self.is_tied(random))
        if key in self.known or not random or isinstance(self, Placing):
            return super().best(columns, random, apart)
        p, value = super().best(columns, random, apart)
        plain, size, k = super().best(columns, [])[0], 1 / np.sqrt(np.mean(self.X ** 2, axis=0)), len(columns)
        ends = []
        for share in (plain[k], -3.0):
            for spread in (0.3, 0.6, 1.0):
                start = np.concatenate([plain, np.log([spread * size[j] for j in random])])
                start[k] = share
                ends.append(self.climb(columns, random, start))
        q, se, top = max(ends, key=lambda a: a[2])
        if top < value + 1e-6:
            return p, value
        for _ in range(12):
            top, score = self.likelihood(q, columns, random)
            V = np.linalg.inv(-self.hessian(q, columns, random, np.minimum(se, 0.3)))
            se = np.sqrt(np.diag(V))
            if np.abs(score * se).max() < 1e-9:
                break
            q = q + V @ score
        assert np.abs(score * se).max() < 1e-8, "the climb has not ended"
        self.known[key] = q, top
        return self.known[key]


class Placed(Placing, Inflated):
    def __init__(self, *arguments):
        super().__init__(*arguments)
        self.prepare(validate_random.DRAWS)


def report(folder, name, case=None, makers=None):
    case = case or CASES[name]
    free, near = makers or (Inflated, Placed)
    distributions = case[5]
    validate_random.DRAWS = draws = 512 if case[2] else 500
    maker = near if case[2] else free
    lines = []
    out = lambda key, value: lines.append(f"{name}.{key},{float(value):.17g}")
    m = maker(folder, case)
    everything, random = list(range(m.X.shape[1])), m.random
    signed = lambda j: m.kind.get(j) in ("positive", "negative")
    p, value = m.best(everything, random)
    entries, k, s = m.entries(random), len(everything), m.s
    steps = np.full(len(p), 0.02)
    if m.is_tied(random):
        steps[k + m.q:] = [0.02 * m.sigma(p[k + m.q:], j) for j, _ in entries]
    start = np.sqrt(np.diag(np.linalg.inv(-m.hessian(p, everything, random, steps))))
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
        J = np.array([slope(lambda h: np.atleast_1d(f(p + h * a * np.eye(len(p))[j])), 0.05) / a for j, a in enumerate(0.1 * se)]).T
        return np.sqrt(np.diag(J @ V @ J.T))
    null = compare([0], [j for j in random if j == 0])
    for key, number in (("n", m.n), ("loglik", value), ("loglik.null", value - null[0] / 2), ("aic", 2 * len(p) - 2 * value), ("bic", np.log(m.n) * len(p) - 2 * value)):
        out(key, number)
    test("overall", "", null)

    def population(j, p):
        mean, d = p[j], m.sigma(p[k + m.q:], j)
        r3, r6 = np.sqrt(3) * d, np.sqrt(6) * d
        return {"normal": lambda: st.norm(mean, d), "uniform": lambda: st.uniform(mean - r3, 2 * r3),
                "triangular": lambda: st.triang(0.5, mean - r6, 2 * r6)}.get(m.kind[j], lambda: st.lognorm(d, scale=np.exp(mean)))()
    for j in everything:
        b, a, label = p[j], se[j], m.labels[j]
        if signed(j):
            sign, mean = 1 if m.kind[j] == "positive" else -1, population(j, p).mean()
            a = delta(lambda p: np.log(population(j, p).mean()))[0]
            ends = sorted(sign * mean * np.exp(z * a) for z in (-CRIT, CRIT))
            for key, number in (("coef", sign * mean), ("se", mean * a), ("lower", ends[0]), ("upper", ends[1])):
                out(f"{key}[{label}]", number)
            continue
        for key, number in (("coef", b), ("se", a), ("stat", b / a), ("p", 2 * np.exp(st.norm.logsf(abs(b / a)))), ("lower", b - CRIT * a), ("upper", b + CRIT * a)):
            out(f"{key}[{label}]", number)
    for j, label in enumerate(m.zero_labels if m.has_zeros or case[4] else []):
        out(f"second.coef[{label}]", p[k + j])
        out(f"second.se[{label}]", se[k + j])
    for v, own in m.zero_blocks.items():
        g = 2 * (value - maker(folder, case, [w for w in m.zero_blocks if w != v]).best(everything, random)[1])
        test("second.test", f"[{v}]", (g, st.chi2.sf(g, len(own))))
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

    def put(kind, middle, a, change=lambda x: x, by=lambda x: 1):
        for key, number in (("extra", change(middle)), ("extra.se", abs(by(middle)) * a), ("extra.lower", change(middle - CRIT * a)), ("extra.upper", change(middle + CRIT * a))):
            out(f"{key}[{kind}]", number)
    if hasattr(m, "dispersion_test"):
        if not case[4]:
            put("cmpDispersion", p[k], se[k], np.exp, np.exp)
        g, df = m.dispersion_test(folder, case, value, everything, random)
        test("intercept", "[cmpDispersion]", (g, st.chi2.sf(g, df)))
    elif m.nb:
        put("overdispersion", p[k + s], se[k + s], np.exp, np.exp)
    for j in random:
        label, sign = m.labels[j], -1 if m.kind[j] == "negative" else 1
        put(f"sd {label}", np.log(population(j, p).std()), delta(lambda p: np.log(population(j, p).std()))[0], np.exp, np.exp)
        if signed(j):
            put(f"log mean {label}", p[j], se[j])
            put(f"log sd {label}", np.log(m.sigma(p[k + m.q:], j)), delta(lambda p: np.log(m.sigma(p[k + m.q:], j)))[0], np.exp, np.exp)
        out(f"random.mean[{label}]", sign * population(j, p).mean())
        out(f"random.sd[{label}]", population(j, p).std())
        out(f"random.positive[{label}]", population(j, p).sf(0) if sign > 0 else 0)
    if m.is_tied(random):
        g = 2 * (value - m.best(everything, random, True)[1])
        out("correlation.stat", g)
        out("correlation.p", st.chi2.sf(g, len(entries) - len(random)))

        def correlation(j, l, p):
            G = m.factor(p[k + m.q:], random)
            return sum(G.get((j, c), 0) * G.get((l, c), 0) for c in random) / (m.sigma(p[k + m.q:], j) * m.sigma(p[k + m.q:], l))
        for a, l in enumerate(m.tied):
            for j in m.tied[:a]:
                r, d = correlation(j, l, p), delta(lambda p: correlation(j, l, p))[0]
                put(f"cor {m.labels[j]};{m.labels[l]}", np.arctanh(r), d / (1 - r * r), np.tanh, lambda x: 1 - np.tanh(x) ** 2)

    # Averages over the draws of each row; for a chosen row those of all units.
    share = lambda p, T: m.share(p[k:k + s], T)
    if m.has_zeros:
        out("extra.zeros", share(p, m.T).mean())
    eta, few = m.index(m.X, m.betas(p, everything, random, m.group), m.offset), min(draws, int(np.ceil(500000 / m.n)))
    for count in range(4):
        out(f"count.share[{count}]", np.mean(share(p, m.T) * (count == 0) + (1 - share(p, m.T)) * np.exp(m.counts(float(count), eta[:, :few], p[k:k + m.q])).mean(axis=1)))
    if any(np.any(m.X[:, j] * (1 if m.kind[j] == "positive" else -1) > 0) for j in random if signed(j)):
        return lines

    def mean(p, X, T):
        return np.mean((1 - share(p, T)) * np.exp(m.index(X, m.betas(p, everything, random, m.group), m.offset)).mean(axis=1))

    def moved(label, level=None, by=0.0):
        """Both matrices with one variable changed."""
        result = []
        for A, labels in ((m.X, m.labels), (m.T, m.zero_labels)):
            A, v = A.copy(), label.split("=")[0]
            for j, own in enumerate(labels):
                if own.split("=")[0] == v:
                    A[:, j] = A[:, j] + by if level is None else float(level and own == label)
            result.append(A)
        return result
    for label in dict.fromkeys(m.labels[1:] + m.zero_labels[1:]):
        if "=" in label:
            on, off = moved(label, True), moved(label, False)
            f = lambda p: mean(p, *on) - mean(p, *off)
        else:
            f = lambda p: slope(lambda h: mean(p, *moved(label, by=h)), 0.02)
        out(f"ame[{label}]", f(p))
        out(f"ame.se[{label}]", delta(f)[0])

    def middle(p):
        betas = m.betas(p, everything, random)
        return np.log(m.amount * (1 - share(p, m.t)[0]) * np.mean(np.exp(sum(m.x[0, j] * beta for j, (beta, _) in betas.items()))))
    a = delta(middle)[0]
    for key, z in (("predict", 0), ("predict.lower", -CRIT), ("predict.upper", CRIT)):
        out(key, np.exp(middle(p) + z * a))
    return lines


def run(name):
    return report(sys.argv[1], name)


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        for lines in pool.map(run, sys.argv[2:] or list(CASES)):
            print("\n".join(lines), flush=True)
