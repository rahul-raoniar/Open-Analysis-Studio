"""Reference results from Python for the multinomial logit with random parameters (Docs/Maths.md, section 7) and, for the
names that start with probit, the multinomial probit (section 12). Prints key,value pairs.

The draws, the Cholesky factor and the climbs are those of validate_random.py. Every coefficient of every category counts as a column
there. Here are the probabilities, written with SciPy's softmax, and what is reported. Derivatives of the averages are numerical.
Usage: validate_multinomial.py <data folder> [names of models]; without names, all of the logit
"""
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.special as sp
import scipy.stats as st

import probit_rows
import validate_random
from validate_random import DRAWS, Simulated
from validate_slopes import CRIT, mixture, slope

VARIABLES, REFERENCES = ["distance_km", "income_thousands", "weather", "travel_card"], {"weather": "Clear", "travel_card": "No"}
AT = {"distance_km": 12, "income_thousands": 40, "weather": "Snow", "travel_card": "Yes"}
SOURCE = ("commutes.csv", "person")
OUTCOMES = {"mode": ["Car", "Bus", "Train"], "road": ["Highway", "Arterial", "Local"]}
# Name, outcome, whether the rows of a person share their coefficients, the random coefficients, correlated.
CASES = [
    ("mode", "mode", True, {("Bus", "Constant"): "normal", ("Train", "Constant"): "normal", ("Train", "distance_km"): "normal"}, False),
    ("mode.correlated", "mode", True, {("Bus", "Constant"): "normal", ("Train", "Constant"): "normal"}, True),
    ("mode.correlated.three", "mode", True, {("Bus", "Constant"): "normal", ("Bus", "distance_km"): "normal", ("Train", "distance_km"): "normal"}, True),
    ("mode.correlated.lognormal", "mode", True, {("Bus", "Constant"): "normal", ("Train", "distance_km"): "positive"}, True),
    ("mode.bounded", "mode", True, {("Bus", "Constant"): "uniform", ("Train", "Constant"): "normal", ("Train", "distance_km"): "triangular"}, False),
    ("mode.category", "mode", True, {("Train", "Constant"): "normal", ("Bus", "travel_card"): "normal"}, False),
    ("road", "road", False, {("Arterial", "distance_km"): "normal", ("Local", "distance_km"): "normal"}, False),
    ("road.correlated", "road", False, {("Arterial", "distance_km"): "normal", ("Local", "distance_km"): "normal"}, True),
    ("road.lognormal", "road", False, {("Local", "distance_km"): "negative"}, False)]
PROBIT_DRAWS = 200
PROBITS = [
    ("probit.mode", "mode", True, {("Bus", "Constant"): "normal", ("Train", "Constant"): "normal", ("Train", "distance_km"): "normal"}, False),
    ("probit.mode.correlated", "mode", True, {("Bus", "Constant"): "normal", ("Train", "Constant"): "normal"}, True),
    ("probit.mode.correlated.lognormal", "mode", True, {("Bus", "Constant"): "normal", ("Train", "distance_km"): "positive"}, True),
    ("probit.mode.bounded", "mode", True, {("Bus", "Constant"): "uniform", ("Train", "Constant"): "normal", ("Train", "distance_km"): "triangular"}, False),
    ("probit.road", "road", False, {("Arterial", "distance_km"): "normal", ("Local", "distance_km"): "normal"}, False)]


class Choice(Simulated):
    is_probit = False

    def shares(self, index):
        """All probabilities from indices with a zero for the base."""
        return probit_rows.shares(index[..., 1:]) if self.is_probit else sp.softmax(index, axis=-1)

    def __init__(self, folder, outcome, has_panel, random, correlated):
        with open(os.path.join(folder, SOURCE[0])) as f:
            table = [r for r in csv.DictReader(f) if "NA" not in r.values()]
        column = lambda v: np.array([r[v] for r in table])
        self.n, self.q, self.known = len(table), 0, {}
        self.is_binary = self.is_count = self.is_ordered = self.is_duration = False
        self.names = OUTCOMES[outcome]
        self.choice = np.array([self.names.index(c) for c in column(outcome)])
        self.grade = self.choice  # only for starting values that are not used here
        self.group = np.unique(column(SOURCE[1]), return_inverse=True)[1] if has_panel else np.arange(self.n)
        self.units = self.group.max() + 1
        Z, self.terms, self.own, x = [np.ones(self.n)], ["Constant"], {"Constant": [0]}, [1.0]
        for v in VARIABLES:
            self.own[v] = []
            for level in sorted(set(column(v)) - {REFERENCES[v]}) if v in REFERENCES else [None]:
                self.own[v].append(len(Z))
                Z.append(column(v).astype(float) if level is None else (column(v) == level).astype(float))
                self.terms.append(v if level is None else f"{v}={level}")
                x.append(AT[v] if level is None else float(AT[v] == level))
        self.Z, self.x, self.width = np.column_stack(Z), np.array(x), len(Z)
        self.X = np.tile(self.Z, 2)
        self.kind = {self.width * (self.names.index(c) - 1) + j: k for (c, v), k in random.items() for j in self.own[v]}
        self.random = sorted(self.kind)
        self.tied = [j for j in self.random if correlated and self.kind[j] not in ("uniform", "triangular")]
        sequence = st.qmc.Halton(len(self.random), scramble=False)
        sequence.fast_forward(101)
        uniform = sequence.random(self.units * DRAWS).reshape(self.units, DRAWS, -1)
        self.w = {j: self.shape(self.kind[j], uniform[:, :, k]) for k, j in enumerate(self.random)}

    def everywhere(self, columns):
        """These columns of the design matrix for both categories."""
        return [self.width * e + j for e in range(2) for j in columns]

    def indices(self, Z, betas):
        """Rows by draws by categories."""
        eta = np.zeros((len(Z), DRAWS, 3))
        for g, (beta, _) in betas.items():
            eta[:, :, g // self.width + 1] += Z[:, [g % self.width]] * beta
        return eta

    def likelihood(self, p, columns, random, want="score"):
        betas = self.betas(p, columns, random, self.group)
        index, totals = self.indices(self.Z, betas), np.zeros((self.units, DRAWS)) + self.log_weight
        if self.is_probit:
            own, slopes_in, _ = probit_rows.probit(index[:, :, 1:], self.choice[:, None])
        else:
            logs = sp.log_softmax(index, axis=2)
            own, slopes_in = logs[np.arange(self.n), :, self.choice], (self.choice[:, None] == np.arange(1, 3))[:, None, :] - np.exp(logs[:, :, 1:])
        np.add.at(totals, self.group, own)
        value = sp.logsumexp(totals, axis=1, keepdims=True)
        share, score = np.exp(totals - value)[self.group], np.zeros(len(p))
        first = share[:, :, None] * slopes_in
        for g, (_, slopes) in betas.items():
            for at, factor in slopes:
                score[at] += np.sum(self.Z[:, [g % self.width]] * first[:, :, g // self.width] * factor)
        return value.sum() - self.units * np.log(DRAWS), score


def report(folder, name, outcome, has_panel, distributions, correlated, maker=Choice):
    lines = []

    def out(key, value):
        if value is not None:
            lines.append(f"multinomial.{name}.{key},{float(value):.17g}")
    m = maker(folder, outcome, has_panel, distributions, correlated)
    everything, random = m.everywhere(range(m.width)), m.random
    k, signed = len(everything), lambda g: m.kind.get(g) in ("positive", "negative")
    p, value = m.best(everything, random)
    entries, steps = m.entries(random), np.full(len(p), 0.02)
    if m.is_tied(random):
        steps[k:] = [0.02 * m.sigma(p[k:], j) for j, _ in entries]
    start = np.sqrt(np.diag(np.linalg.inv(-m.hessian(p, everything, random, steps))))
    V = np.linalg.inv(-m.hessian(p, everything, random, 0.03 * start))
    se = np.sqrt(np.diag(V))
    delta = lambda f: np.sqrt(np.diag((J := np.array([slope(lambda h: np.atleast_1d(f(p + h * s * np.eye(len(p))[j])), 0.05) / s
                                                      for j, s in enumerate(0.1 * se)]).T) @ V @ J.T))

    def compare(columns, kept):
        g, gone = 2 * (value - m.best(columns, kept)[1]), [j for j in random if j not in kept]
        others = len(everything) - len(columns) + len(entries) - len(random) - len(m.entries(kept)) + len(kept)
        return g, None if any(signed(j) and j not in columns for j in gone) else mixture(g, others, len(gone))

    def test(kind, label, result):
        out(f"{kind}.stat{label}", result[0])
        out(f"{kind}.p{label}", result[1])
    constants = m.everywhere([0])
    null = compare(constants, [g for g in random if g in constants])
    for key, number in (("n", m.n), ("loglik", value), ("loglik.null", value - null[0] / 2), ("aic", 2 * len(p) - 2 * value),
                        ("bic", np.log(m.n) * len(p) - 2 * value)):
        out(key, number)
    test("overall", "", null)
    label = lambda g, gap="": f"{m.names[g // m.width + 1]}:{gap}{m.terms[g % m.width]}"

    # The mean and standard deviation of each random coefficient, from SciPy's own distributions.
    def population(g, p):
        mean, s = p[g], m.sigma(p[k:], g)
        r3, r6 = np.sqrt(3) * s, np.sqrt(6) * s
        return {"normal": lambda: st.norm(mean, s), "uniform": lambda: st.uniform(mean - r3, 2 * r3),
                "triangular": lambda: st.triang(0.5, mean - r6, 2 * r6)}.get(m.kind[g], lambda: st.lognorm(s, scale=np.exp(mean)))()
    for g in everything:
        b, s = p[g], se[g]
        if signed(g):
            sign, mean = 1 if m.kind[g] == "positive" else -1, population(g, p).mean()
            s = delta(lambda p: np.log(population(g, p).mean()))[0]
            ends = sorted(sign * mean * np.exp(z * s) for z in (-CRIT, CRIT))
            table = (("coef", sign * mean), ("se", mean * s), ("lower", ends[0]), ("upper", ends[1]))
        else:
            table = (("coef", b), ("se", s), ("stat", b / s), ("p", 2 * st.norm.sf(abs(b / s))), ("lower", b - CRIT * s), ("upper", b + CRIT * s))
        for key, number in table:
            out(f"{key}[{label(g)}]", number)
    R, det = np.corrcoef(m.Z[:, 1:], rowvar=False), np.linalg.det
    for v in VARIABLES:
        own = m.everywhere(m.own[v])
        test("test", f"[{v}]", compare([g for g in everything if g not in own], [g for g in random if g not in own]))
        o = [j - 1 for j in m.own[v]]
        rest = [j for j in range(len(R)) if j not in o]
        out(f"vif[{v}]", (det(R[np.ix_(o, o)]) * det(R[np.ix_(rest, rest)]) / det(R)) ** (1 / len(o)))
    for v, own in m.own.items():
        gone = [g for g in random if g % m.width in own]
        if gone:
            test("slope", f"[{v}]", compare(everything, [g for g in random if g not in gone]))
    test("extra", "", compare(everything, []))

    def put(kind, middle, s, change=lambda x: x, by=lambda x: 1):
        for key, number in (("extra", change(middle)), ("extra.se", abs(by(middle)) * s), ("extra.lower", change(middle - CRIT * s)),
                            ("extra.upper", change(middle + CRIT * s))):
            out(f"{key}[{kind}]", number)
    for g in random:
        name_of, sign = label(g, " "), -1 if m.kind[g] == "negative" else 1
        put(f"sd {name_of}", np.log(population(g, p).std()), delta(lambda p: np.log(population(g, p).std()))[0], np.exp, np.exp)
        if signed(g):
            put(f"log mean {name_of}", p[g], se[g])
            put(f"log sd {name_of}", np.log(m.sigma(p[k:], g)), delta(lambda p: np.log(m.sigma(p[k:], g)))[0], np.exp, np.exp)
        out(f"random.mean[{name_of}]", sign * population(g, p).mean())
        out(f"random.sd[{name_of}]", population(g, p).std())
        out(f"random.positive[{name_of}]", population(g, p).sf(0) if sign > 0 else 0)
    if m.is_tied(random):
        g = 2 * (value - m.best(everything, random, True)[1])
        out("correlation.stat", g)
        out("correlation.p", st.chi2.sf(g, len(entries) - len(random)))

        def moments(a, b, p):
            """The correlation of the normal terms, and that of the coefficients if the second one can be lognormal."""
            G = m.factor(p[k:], random)
            shared = sum(G.get((a, c), 0) * G.get((b, c), 0) for c in random)
            rho, s = shared / (m.sigma(p[k:], a) * m.sigma(p[k:], b)), population(b, p)
            if not signed(b):
                return rho, rho
            product = (p[a] + shared) * s.mean()  # E[x exp(y)] = (E x + Cov(x, y)) E exp(y)
            return (product - p[a] * s.mean()) / (m.sigma(p[k:], a) * s.std()), rho
        for i, b in enumerate(m.tied):
            for a in m.tied[:i]:
                for which, prefix in ((0, "cor "), (1, "cor log ")) if signed(b) else ((0, "cor "),):
                    r, s = moments(a, b, p)[which], delta(lambda p: moments(a, b, p)[which])[0]
                    key = f"[{prefix}{label(a, ' ')};{label(b, ' ')}]"
                    for kind, number in (("extra", r), ("extra.se", s), ("extra.lower", np.tanh(np.arctanh(r) - CRIT * s / (1 - r ** 2))),
                                         ("extra.upper", np.tanh(np.arctanh(r) + CRIT * s / (1 - r ** 2)))):
                        out(kind + key, number)

    # Averages over draws: the own ones of each row, or those of all units for a chosen row.
    def shares(p, Z):
        return m.shares(m.indices(Z, m.betas(p, everything, random, m.group))).mean(axis=1)

    def pooled(p):
        betas = m.betas(p, everything, random)
        return m.shares(m.indices(np.tile(m.x, (m.units, 1)), betas)).mean(axis=(0, 1))

    def effect(v, j, p):
        if v not in REFERENCES:
            e = np.eye(m.width)[j]
            return slope(lambda h: shares(p, m.Z + h * e).mean(axis=0), 0.02)
        off = m.Z.copy()
        off[:, m.own[v]] = 0
        on = off.copy()
        on[:, j] = 1
        return (shares(p, on) - shares(p, off)).mean(axis=0)
    for v in VARIABLES:
        for j in m.own[v]:
            for c, a, s in zip(m.names, effect(v, j, p), delta(lambda p: effect(v, j, p))):
                out(f"ame[{c}:{m.terms[j]}]", a)
                out(f"ame.se[{c}:{m.terms[j]}]", s)
    out("share.correct", np.mean(shares(p, m.Z).argmax(axis=1) == m.choice))
    for c, a, s in zip(m.names, pooled(p), delta(pooled)):
        out(f"predict[{c}]", a)
        out(f"predict.lower[{c}]", a - CRIT * s)
        out(f"predict.upper[{c}]", a + CRIT * s)
    return lines


class Probit(Choice):
    is_probit = True


def run(case):
    global DRAWS
    if case[0].startswith("probit"):
        DRAWS = validate_random.DRAWS = PROBIT_DRAWS
        return report(sys.argv[1], *case, maker=Probit)
    return report(sys.argv[1], *case)


if __name__ == "__main__":
    with ProcessPoolExecutor(max(2, os.cpu_count() - 4)) as pool:
        for lines in pool.map(run, [c for c in (CASES if len(sys.argv) < 3 else CASES + PROBITS) if len(sys.argv) < 3 or c[0] in sys.argv[2:]]):
            print("\n".join(lines))
