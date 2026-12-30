"""Reference results from Python for the multinomial logit with random intercepts and slopes (Docs/Maths.md, section 11) and,
for the names that start with probit, the multinomial probit (section 12). Prints key,value pairs.

The integral over the random effects uses Gauss-Hermite points placed by the peak and curvature of each group. The gradient is that of (129),
and second derivatives, and the derivatives of the averages, are differences. Averages over new groups use one fixed grid.
Usage: validate_multinomial_groups.py <data folder> [names of models]; without names, all of the logit
"""
import csv
import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.optimize as so
import scipy.special as sp
import scipy.stats as st

import probit_rows
from validate_slopes import CRIT, mixture, slope

COMMUTES = ("commutes.csv", "person", "mode", ["Car", "Bus", "Train"], ["distance_km", "income_thousands", "weather", "travel_card"],
            {"weather": "Clear", "travel_card": "No"}, {"distance_km": 12, "income_thousands": 40, "weather": "Snow", "travel_card": "Yes"})
CLINICS = ("clinics.csv", "clinic", "treatment", ["Advice", "Exercise", "Medicine", "Surgery"], ["severity", "age", "insured"],
           {"insured": "No"}, {"severity": 0.5, "age": 45, "insured": "Yes"})
# Name, data, the random effects as pairs of a category and a variable, correlated.
CASES = [("groups", COMMUTES, [("Bus", "Constant"), ("Train", "Constant")], True),
         ("groups.independent", COMMUTES, [("Bus", "Constant"), ("Train", "Constant")], False),
         ("groups.one", COMMUTES, [("Train", "Constant")], True),
         ("groups.slopes", COMMUTES, [("Bus", "distance_km"), ("Train", "distance_km")], False),
         ("groups.category", COMMUTES, [("Train", "Constant"), ("Bus", "travel_card")], False),
         ("groups.four", CLINICS, [("Exercise", "Constant"), ("Medicine", "Constant"), ("Surgery", "Constant")], True),
         ("groups.slope", CLINICS, [("Exercise", "Constant"), ("Surgery", "Constant"), ("Surgery", "severity")], False)]
PROBITS = [("probit.groups", COMMUTES, [("Bus", "Constant"), ("Train", "Constant")], True),
           ("probit.groups.one", COMMUTES, [("Train", "Constant")], True),
           ("probit.groups.slopes", COMMUTES, [("Bus", "distance_km"), ("Train", "distance_km")], False),
           ("probit.groups.category", COMMUTES, [("Train", "Constant"), ("Bus", "travel_card")], False),
           ("probit.groups.four", CLINICS, [("Exercise", "Constant"), ("Surgery", "Constant")], True)]
# Points in each direction. The slope of a number needs more: with 30 in place of 110 the log-likelihood of groups.slopes is off by 2e-6.
POINTS, SLOPE_POINTS = {0: 1, 1: 40, 2: 30, 3: 16}, {1: 80, 2: 110, 3: 32}


class Model:
    def __init__(self, folder, source, random, is_probit=False):
        self.is_probit = is_probit
        file, group, outcome, self.names, self.variables, references, at = source
        with open(os.path.join(folder, file)) as f:
            table = [r for r in csv.DictReader(f) if "NA" not in r.values()]
        table.sort(key=lambda r: r[group])
        column = lambda v: np.array([r[v] for r in table])
        self.n, self.y = len(table), np.array([self.names.index(c) for c in column(outcome)])
        self.groups, self.first, self.group = np.unique(column(group), return_index=True, return_inverse=True)
        X, self.terms, self.own, x = [np.ones(self.n)], ["Constant"], {"Constant": [0]}, [1.0]
        for v in self.variables:
            self.own[v] = []
            for level in sorted(set(column(v)) - {references[v]}) if v in references else [None]:
                self.own[v].append(len(X))
                X.append(column(v).astype(float) if level is None else (column(v) == level).astype(float))
                self.terms.append(v if level is None else f"{v}={level}")
                x.append(at[v] if level is None else float(at[v] == level))
        self.X, self.x, self.k, self.E = np.column_stack(X), np.array(x), len(X), len(self.names) - 1
        self.random = sorted((self.names.index(c) - 1) * self.k + j for c, v in random for j in self.own[v])
        self.numbers, self.fine = {self.own[v][0] for v in self.variables if v not in references}, True
        self.chosen = (self.y[:, None] == np.arange(1, self.E + 1)).astype(float)

    def everywhere(self, columns):
        return [e * self.k + j for e in range(self.E) for j in columns]

    def entries(self, d, correlated):
        return [(a, b) for a in range(d) for b in range(a + 1) if a == b or correlated]

    def split(self, p, columns, d, correlated):
        b, G, c = np.zeros(self.k * self.E), np.zeros((d, d)), len(columns)
        b[columns] = p[:c]
        for value, (i, j) in zip(p[c:], self.entries(d, correlated)):
            G[i, j] = np.exp(value) if i == j else value
        return b.reshape(self.E, self.k), G

    def loads(self, X, random, G):
        """Rows by categories by standard normal terms."""
        a = np.zeros((len(X), self.E, len(random)))
        for i, g in enumerate(random):
            a[:, g // self.k] += X[:, [g % self.k]] * G[i]
        return a

    def fine_needed(self, random):
        return any(g % self.k in self.numbers for g in random)

    def points(self, eta, a, random):
        """The points of every group and the logarithm of their weights, with the normal density in them."""
        d, J = a.shape[2], len(self.groups)
        if d == 0:
            return np.zeros((J, 1, 0)), np.zeros((J, 1))
        v, add = np.zeros((J, d)), lambda z: np.add.reduceat(z, self.first)
        for _ in range(200):
            index = eta + np.einsum("ied,id->ie", a, v[self.group])
            if self.is_probit:
                _, g, H = probit_rows.probit(index, self.y, True)
                slopes, N = -v + add(np.einsum("ie,ied->id", g, a)), np.eye(d) - add(np.einsum("ief,iec,ifd->icd", H, a, a))
            else:
                q = sp.softmax(np.column_stack([np.zeros(self.n), index]), axis=1)[:, 1:]
                slopes = -v + add(np.einsum("ie,ied->id", self.chosen - q, a))
                mean = np.einsum("ie,ied->id", q, a)
                N = np.eye(d) + add(np.einsum("ie,iec,ied->icd", q, a, a) - mean[:, :, None] * mean[:, None, :])
            step = np.linalg.solve(N, slopes[:, :, None])[:, :, 0]
            size = np.sqrt(np.sum(step * slopes, axis=1))
            v = v + step / (1 + np.where(size > 0.3, size, 0))[:, None]
            if size.max() < 1e-9:
                break
        K = np.linalg.inv(np.linalg.cholesky(N)).transpose(0, 2, 1)
        node, weight = np.polynomial.hermite_e.hermegauss((SLOPE_POINTS if self.fine and self.fine_needed(random) else POINTS)[d])
        u = np.array(list(itertools.product(node, repeat=d)))
        logs = np.array(list(itertools.product(np.log(weight), repeat=d))).sum(1) + 0.5 * (u ** 2).sum(1)
        V = v[:, None, :] + np.einsum("gcd,qd->gqc", K, u)
        return V, logs + np.linalg.slogdet(K)[1][:, None] - 0.5 * (V ** 2).sum(2) - d / 2 * np.log(2 * np.pi)

    def likelihood(self, p, columns, random, correlated, want=("value", "score")):
        d = len(random)
        b, G = self.split(p, columns, d, correlated)
        eta, a = self.X @ b.T, self.loads(self.X, random, G)
        V, logs = self.points(eta, a, random)
        parts = np.array_split(np.arange(logs.shape[1]), 1 + logs.shape[1] // 2500)

        def log_p(part):
            """log P of the outcome and its slopes in the indices."""
            index = eta[:, None, :] + np.einsum("ied,iqd->iqe", a, V[:, part][self.group])
            if self.is_probit:
                return probit_rows.probit(index, self.y[:, None])[:2]
            logs = sp.log_softmax(np.concatenate([np.zeros(index.shape[:2] + (1,)), index], axis=2), axis=2)
            return logs[np.arange(self.n), :, self.y], self.chosen[:, None, :] - np.exp(logs[:, :, 1:])
        logp = [log_p(part) for part in parts[:1]]
        total = np.concatenate([np.add.reduceat((logp[0] if i == 0 else log_p(part))[0], self.first)
                                for i, part in enumerate(parts)], axis=1) + logs
        value = sp.logsumexp(total, axis=1, keepdims=True)
        weight = np.exp(total - value)
        if "effects" in want:
            return np.einsum("gq,gqd->gd", weight, V) @ G.T
        score = 0
        for i, part in enumerate(parts):
            first = weight[:, part][self.group][:, :, None] * (logp[0] if i == 0 else log_p(part))[1]
            own = [(self.X[:, g % self.k] * first[:, :, g // self.k].sum(1)).sum() for g in columns]
            for a_, b_ in self.entries(d, correlated):
                part_sum = np.sum(self.X[:, [random[a_] % self.k]] * first[:, :, random[a_] // self.k] * V[:, part][self.group][:, :, b_])
                own.append(part_sum * (G[a_, a_] if a_ == b_ else 1))
            score = score + np.array(own)
        return value.sum(), score

    def hessian(self, p, *model, steps):
        H = np.array([slope(lambda h: self.likelihood(p + h * s * np.eye(len(p))[j], *model)[1], 1) / s for j, s in enumerate(steps)])
        return (H + H.T) / 2

    def fit(self, columns, random, correlated, start):
        """Climbs with the gradient, first with BFGS and then with Newton's steps."""
        f = lambda p: [-z for z in self.likelihood(p, columns, random, correlated)]
        r = so.minimize(f, start, jac=True, method="BFGS", options={"gtol": 1e-6, "maxiter": 500})
        return r.x, -r.fun

    def averages(self, p, X, random, correlated, slopes=()):
        """Probabilities of rows from new groups, and their slopes in some variables."""
        b, G = self.split(p, self.everywhere(range(self.k)), len(random), correlated)
        a, d = self.loads(X, random, G), len(random)
        full = np.concatenate([np.zeros((len(X), 1, d)), a], axis=1)
        gaps = np.sqrt(max(np.sum((full[:, c] - full[:, m]) ** 2, axis=1).max() for c in range(self.E + 1) for m in range(c)))
        h = min(0.5, 0.95 / gaps)
        line = h * (np.arange(-np.ceil(7.2 / h), np.ceil(7.2 / h) + 1) + 0.37)
        V = np.array(list(itertools.product(line, repeat=d)))
        V = V[(V ** 2).sum(1) < 50]
        w = np.exp(-0.5 * (V ** 2).sum(1)) * (h / np.sqrt(2 * np.pi)) ** d
        result, moved = np.zeros((1 + len(slopes), len(X), self.E + 1)), []
        for j in slopes:
            beta = np.zeros((len(V), self.E + 1))
            beta[:, 1:] = b[:, j]
            for i, g in enumerate(random):
                if g % self.k == j:
                    beta[:, g // self.k + 1] += V @ G[i]
            moved.append(beta)
        for rows in np.array_split(np.arange(len(X)), max(1, len(X) * len(V) // 1_000_000)):
            index = np.zeros((len(rows), len(V), self.E + 1))
            index[:, :, 1:] = (X[rows] @ b.T)[:, None, :] + np.einsum("ied,qd->iqe", a[rows], V)
            if self.is_probit:
                for c in range(self.E + 1):
                    logs, g, _ = probit_rows.probit(index[:, :, 1:], c)
                    result[0, rows, c] = np.exp(logs) @ w
                    for s, beta in enumerate(moved):
                        result[1 + s, rows, c] = (np.exp(logs) * np.einsum("iqe,qe->iq", g, beta[:, 1:])) @ w
                continue
            q = sp.softmax(index, axis=2)
            result[0, rows] = np.einsum("iqe,q->ie", q, w)
            for s, beta in enumerate(moved):
                result[1 + s, rows] = np.einsum("iqe,q->ie", q * (beta - np.sum(q * beta, axis=2, keepdims=True)), w)
        return result


def report(folder, name, source, pairs, correlated):
    lines = []

    def out(key, value):
        lines.append(f"multinomial.{name}.{key},{float(value):.17g}")
    m = Model(folder, source, pairs, name.startswith("probit"))
    everything, random, d = m.everywhere(range(m.k)), m.random, len(m.random)
    correlated = correlated and d > 1
    entries, k = m.entries(d, correlated), len(everything)
    sizes = [np.sqrt(np.mean(m.X[:, g % m.k] ** 2)) for g in random]
    begin = lambda kept, tied: [np.log(0.7 / sizes[random.index(kept[a])]) if a == b else 0.05 for a, b in m.entries(len(kept), tied)]

    def best(columns, kept, tied):
        scale = np.array([1 / np.sqrt(np.mean(m.X[:, g % m.k] ** 2)) for g in columns])
        model = (columns, kept, tied)
        m.fine = False
        ordinary = m.fit(columns, [], False, np.zeros(len(columns)))[0]
        # The variables differ in size, so the climb is on scaled coefficients.
        full = np.concatenate([scale, np.ones(len(m.entries(len(kept), tied)))])
        f = lambda q: (lambda r: (-r[0], -r[1] * full))(m.likelihood(q * full, *model))
        r = so.minimize(f, np.concatenate([ordinary, begin(kept, tied)]) / full, jac=True, method="BFGS", options={"gtol": 1e-7, "maxiter": 500})
        p, value = r.x * full, -r.fun
        if m.fine_needed(kept):
            # The climb used few points. Newton's steps with the score from many points finish it.
            H = m.hessian(p, *model, steps=0.02 * full)
            m.fine = True
            for _ in range(4):
                p = p - np.linalg.solve(H, m.likelihood(p, *model)[1])
            value = m.likelihood(p, *model)[0]
        return p, value
    model = (everything, random, correlated)
    p, value = best(*model)
    m.fine = False
    steps = np.concatenate([[0.02 / np.sqrt(np.mean(m.X[:, g % m.k] ** 2)) for g in everything], np.full(len(entries), 0.02)])
    H = m.hessian(p, *model, steps=steps)
    m.fine = True
    for _ in range(3):
        p = p - np.linalg.solve(H, m.likelihood(p, *model)[1])
    value = m.likelihood(p, *model)[0]
    V = np.linalg.inv(-m.hessian(p, *model, steps=0.05 * np.sqrt(np.diag(np.linalg.inv(-H)))))
    se = np.sqrt(np.diag(V))

    def compare(columns, kept, tied=None):
        tied = correlated and len(kept) > 1 if tied is None else tied
        g, gone = 2 * (value - best(columns, kept, tied)[1]), d - len(kept)
        others = k - len(columns) + len(entries) - d - len(m.entries(len(kept), tied)) + len(kept)
        return g, mixture(g, others, gone)

    def test(kind, label, result):
        out(f"{kind}.stat{label}", result[0])
        out(f"{kind}.p{label}", result[1])
    constants = m.everywhere([0])
    null = compare(constants, [g for g in random if g in constants])
    for key, number in (("n", m.n), ("loglik", value), ("loglik.null", value - null[0] / 2), ("aic", 2 * len(p) - 2 * value),
                        ("bic", np.log(m.n) * len(p) - 2 * value)):
        out(key, number)
    test("overall", "", null)
    for g in everything:
        b, s = p[g], se[g]
        for key, number in (("coef", b), ("se", s), ("stat", b / s), ("p", 2 * st.norm.sf(abs(b / s))), ("lower", b - CRIT * s), ("upper", b + CRIT * s)):
            out(f"{key}[{m.names[g // m.k + 1]}:{m.terms[g % m.k]}]", number)
    R, det = np.corrcoef(m.X[:, 1:], rowvar=False), np.linalg.det
    for v in m.variables:
        own = m.everywhere(m.own[v])
        test("test", f"[{v}]", compare([g for g in everything if g not in own], [g for g in random if g not in own]))
        o = [j - 1 for j in m.own[v]]
        rest = [j for j in range(len(R)) if j not in o]
        out(f"vif[{v}]", det(R[np.ix_(o, o)]) * det(R[np.ix_(rest, rest)]) / det(R)) if len(o) == 1 else out(
            f"vif[{v}]", (det(R[np.ix_(o, o)]) * det(R[np.ix_(rest, rest)]) / det(R)) ** (1 / len(o)))
    test("extra", "", compare(everything, []))
    if correlated:
        g = 2 * (value - best(everything, random, False)[1])
        out("correlation.stat", g)
        out("correlation.p", st.chi2.sf(g, len(entries) - d))

    delta = lambda f, h=1: np.sqrt(np.diag((J := np.array([slope(lambda t: np.atleast_1d(f(p + t * s * np.eye(len(p))[j])), 1) / s
                                                           for j, s in enumerate(0.1 * h * se)]).T) @ V @ J.T))
    spread = lambda p: (lambda G: G @ G.T)(m.split(p, everything, d, correlated)[1])
    label = [f"{m.names[g // m.k + 1]}: {'intercept' if g % m.k == 0 else m.terms[g % m.k]}" for g in random]
    m.fine = True
    own = m.likelihood(p, *model, want=("effects",))
    S = spread(p)
    for a, g in enumerate(random):
        middle = 0.5 * np.log(S[a, a])
        s = delta(lambda p: 0.5 * np.log(spread(p)[a, a]))[0]
        for key, number in (("extra", np.exp(middle)), ("extra.se", np.exp(middle) * s), ("extra.lower", np.exp(middle - CRIT * s)),
                            ("extra.upper", np.exp(middle + CRIT * s))):
            out(f"{key}[sd {label[a]}]", number)
        test("effect", f"[{label[a]}]", compare(everything, [f for f in random if f != g]))
        if g % m.k:
            out(f"effect.positive[{label[a]}]", st.norm.cdf(p[g] / np.exp(middle)))
        elif sum(f // m.k == g // m.k for f in random) == 1:
            logit = 2 * middle - (0 if m.is_probit else np.log(np.pi ** 2 / 3))
            for key, number in (("icc", logit), ("icc.lower", logit - 2 * CRIT * s), ("icc.upper", logit + 2 * CRIT * s)):
                out(f"{key}[{label[a]}]", sp.expit(number))
        for j in range(5):
            out(f"effect.group[{label[a]};{m.groups[j]}]", own[j, a] + (p[g] if g % m.k else 0))
        for b in range(a if correlated else 0):
            r = S[a, b] / np.sqrt(S[a, a] * S[b, b])
            s = delta(lambda p: (lambda S: S[a, b] / np.sqrt(S[a, a] * S[b, b]))(spread(p)))[0]
            for key, number in (("extra", r), ("extra.se", s), ("extra.lower", np.tanh(np.arctanh(r) - CRIT * s / (1 - r * r))),
                                ("extra.upper", np.tanh(np.arctanh(r) + CRIT * s / (1 - r * r)))):
                out(f"{key}[cor {label[b]};{label[a]}]", number)

    # Averages over new groups.
    X, count = np.unique(m.X, axis=0, return_counts=True)
    shares = m.averages(p, m.X, random, correlated)[0]
    out("share.correct", np.mean(shares[np.arange(m.n), m.y] >= shares.max(axis=1)))
    numeric = [m.own[v][0] for v in m.variables if v not in source[5]]

    def effects(p):
        """All marginal effects, by column and category, then the prediction."""
        rows = {j: s for j, s in zip(numeric, count @ m.averages(p, X, random, correlated, numeric)[1:] / m.n)}
        for v in source[5]:
            for j in [None] + m.own[v]:
                Z = m.X.copy()
                Z[:, m.own[v]] = 0
                if j:
                    Z[:, j] = 1
                Z, times = np.unique(Z, axis=0, return_counts=True)
                rows[j or v] = times @ m.averages(p, Z, random, correlated)[0] / m.n
            for j in m.own[v]:
                rows[j] = rows[j] - rows[v]
        return np.concatenate([rows[j] for j in range(1, m.k)] + [m.averages(p, m.x[None], random, correlated)[0, 0]])
    values, errors = effects(p), delta(effects, 2)
    for i, (value, s) in enumerate(zip(values, errors)):
        j, c = divmod(i, m.E + 1)
        if j < m.k - 1:
            out(f"ame[{m.names[c]}:{m.terms[j + 1]}]", value)
            out(f"ame.se[{m.names[c]}:{m.terms[j + 1]}]", s)
        else:
            out(f"predict[{m.names[c]}]", value)
            out(f"predict.lower[{m.names[c]}]", value - CRIT * s)
            out(f"predict.upper[{m.names[c]}]", value + CRIT * s)
    return lines


def run(case):
    return report(sys.argv[1], *case)


if __name__ == "__main__":
    cases = [c for c in (CASES if len(sys.argv) < 3 else CASES + PROBITS) if len(sys.argv) < 3 or c[0] in sys.argv[2:]]
    with ProcessPoolExecutor(min(len(cases), 7)) as pool:
        for lines in pool.map(run, cases):
            print("\n".join(lines), flush=True)
