"""Draws for linear regression with random parameters (section 21 of Docs/Maths.md), against exact values.

The model is the log-normal duration model of validate_random.py with y as the logarithm of the time. The exact value integrates every
normal coefficient in closed form, (204), and the one other coefficient by Gauss-Legendre points.
Usage: linear_parameters.py accuracy | real | fits <data sets> <case>
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.special import logsumexp, ndtr

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import validate_random  # noqa: E402
from placed import Placing, term  # noqa: E402
from validate_random import Simulated  # noqa: E402
from validate_slopes import slope  # noqa: E402

V, W = np.polynomial.legendre.leggauss(400)
V, W = 8.5 * V, 8.5 * W


class Linear(Simulated):
    def __init__(self, y, X, group, kind, draws):
        validate_random.DRAWS = draws
        self.model, self.n, self.q, self.y = "logNormal", len(y), 1, y
        self.is_binary = self.is_count = self.is_ordered = False
        self.is_duration, self.t, self.ended, self.offset = True, np.exp(y), np.ones(len(y), bool), np.zeros(len(y))
        self.group, self.units, self.X, self.kind, self.random, self.tied, self.known = group, group.max() + 1, X, kind, sorted(kind), [], {}
        self.grade = np.zeros(1)  # only ordered models have categories
        self.prepare(draws)

    def prepare(self, draws):
        u = validate_random.st.qmc.Halton(len(self.random), scramble=False)
        u.fast_forward(101)
        u = u.random(self.units * draws).reshape(self.units, draws, -1)
        self.w = {j: self.shape(self.kind[j], u[:, :, k]) for k, j in enumerate(self.random)}

    def value(self, p):
        """(83), with the logarithm of the density of y and not of exp(y)."""
        everything = range(self.X.shape[1])
        if isinstance(self, Placed):
            self.place(p, everything, self.random)
        return self.likelihood(p, everything, self.random, "value") + self.y.sum()

    def exact(self, p):
        k = self.X.shape[1]
        b, e, s = p[:k], np.exp(-p[k]), np.exp(p[k + 1:])
        normal = [(j, a) for a, j in enumerate(self.random) if self.kind[j] == "normal"]
        other = [(j, a) for a, j in enumerate(self.random) if self.kind[j] != "normal"]
        assert len(other) < 2
        total = 0.0
        for u in range(self.units):
            i = self.group == u
            r = self.y[i] - self.X[i] @ np.where([j in [o[0] for o in other] for j in range(k)], 0, b)
            C = e**2 * np.eye(i.sum()) + sum((s[a]**2 * np.outer(self.X[i, j], self.X[i, j]) for j, a in normal), np.zeros((i.sum(),) * 2))
            L = np.linalg.cholesky(C)
            if other:
                (j, a), sign = other[0], {"positive": 1, "negative": -1}.get(self.kind[other[0][0]], 0)
                beta = b[j] + s[a] * term(self.kind[j], V)[0]
                beta = sign * np.exp(beta) if sign else beta
                own = np.linalg.solve(L, r[:, None] - self.X[i][:, [j]] * beta)
                total += logsumexp(-(own**2).sum(0) / 2 - V**2 / 2 + np.log(W)) - np.log(2 * np.pi) / 2
            else:
                total -= (np.linalg.solve(L, r)**2).sum() / 2
            total -= np.log(np.diag(L)).sum() + i.sum() * np.log(2 * np.pi) / 2
        return total


class Placed(Placing, Linear):
    pass


def data(seed, units, rows, kind, error):
    """Two variables. The constant has mean 1, the coefficients 0.5 and -0.4, and every random one a spread of 0.5."""
    r = np.random.default_rng(seed)
    size = np.full(units, rows[0]) if len(rows) == 1 else r.integers(*rows, endpoint=True, size=units)
    group = np.repeat(np.arange(units), size)
    X = np.column_stack([np.ones(len(group)), r.normal(size=len(group)), r.normal(size=len(group))])
    b = np.array([1, 0.5, -0.4])
    at = {j: np.log(abs(b[j])) if k in ("positive", "negative") else b[j] for j, k in kind.items()}
    beta = np.tile(b, (units, 1))
    for j, k in kind.items():
        c = at[j] + 0.5 * term(k, r.normal(size=units))[0]
        beta[:, j] = c if k not in ("positive", "negative") else np.sign(b[j]) * np.exp(c)
    y = (X * beta[group]).sum(1) + error * r.normal(size=len(group))
    return y, X, group, np.array([at.get(j, b[j]) for j in range(3)] + [-np.log(error)] + [np.log(0.5)] * len(kind))


TWO = {0: "normal", 1: "normal"}
SHAPES = {"normal, normal": TWO, "normal, uniform": {0: "normal", 1: "uniform"}, "normal, triangular": {0: "normal", 1: "triangular"}, "normal, lognormal": {0: "normal", 1: "positive"}}


def errors(job):
    seed, units, rows, error, shape = job
    y, X, group, p = data(seed, units, rows, SHAPES[shape], error)
    exact = Linear(y, X, group, SHAPES[shape], 8).exact(p)
    return [kind(y, X, group, SHAPES[shape], draws).value(p) - exact for kind, draws in ((Linear, 500), (Linear, 5000), (Placed, 512), (Placed, 2048))]


def accuracy():
    print("largest error of the log-likelihood at the true parameters, 4 data sets a line: 500 Halton, 5,000 Halton, 512 placed, 2,048 placed")
    lines = [(units, rows, error, shape) for units, rows in ((100, (5, 15)),) for error in (1.0, 0.3, 0.1) for shape in SHAPES]
    with ProcessPoolExecutor(8) as pool:
        for at, e in zip(lines, np.array(list(pool.map(errors, [(seed, *at) for at in lines for seed in range(4)]))).reshape(len(lines), 4, 4)):
            print(f"{at[0]} units of {at[1]} rows, error {at[2]}, {at[3]:20s}", *(f"{x:10.4f}" for x in abs(e).max(0)), flush=True)


CASES = {"panel": (100, (5, 15), TWO, 1.0), "precise": (100, (5, 15), TWO, 0.3), "uniform": (100, (5, 15), SHAPES["normal, uniform"], 1.0),
         "triangular": (100, (5, 15), SHAPES["normal, triangular"], 1.0), "lognormal": (100, (5, 15), SHAPES["normal, lognormal"], 1.0),
         "few": (12, (15, 45), TWO, 1.0), "single": (1500, (1,), {1: "normal"}, 0.5)}


def fit(job):
    seed, case = job
    units, rows, kind, error = CASES[case]
    y, X, group, truth = data(1000 + seed, units, rows, kind, error)
    m = Placed(y, X, group, kind, 512)
    everything = list(range(3))
    try:
        p, _ = m.best(everything, m.random)
    except (AssertionError, np.linalg.LinAlgError) as problem:
        return None, str(problem)
    if p is None:
        return None, "a spread is zero"
    se = np.sqrt(np.diag(np.linalg.inv(-m.hessian(p, everything, m.random, np.full(len(p), 0.02)))))
    return p - truth, se, abs(m.value(p) - m.exact(p))


def fits(count, case):
    with ProcessPoolExecutor(8) as pool:
        ends = list(pool.map(fit, [(seed, case) for seed in range(count)]))
    good = [e for e in ends if e[0] is not None]
    D, S = (np.array([e[i] for e in good]) for i in (0, 1))
    print(f"{case}: {len(good)} of {count} fits;", *sorted({e[1] for e in ends if e[0] is None}))
    print("  mean error      ", *(f"{x:8.3f}" for x in D.mean(0)), "  (constant, two coefficients, -log error, log spreads)")
    print("  spread / mean se", *(f"{x:8.2f}" for x in D.std(0) / S.mean(0)))
    print("  coverage of 95% ", *(f"{x:8.3f}" for x in (abs(D) < 1.96 * S).mean(0)))
    print(f"  largest error of the log-likelihood at the estimates {max(e[2] for e in good):.4f}", flush=True)


def real():
    """routes.csv with the logarithm of the clearance time, as in linear_parameters.R, where nlme gives the exact answer."""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "routes.csv")) as f:
        table = [r for r in validate_random.csv.DictReader(f) if "NA" not in r.values()]
    number = lambda v: np.array([float(r[v]) for r in table])
    surface = np.array([r["surface"] for r in table])
    X = np.column_stack([np.ones(len(table)), number("traffic_thousands"), number("curvature")] + [(surface == v).astype(float) for v in sorted(set(surface) - {"Good"})])
    group = np.unique([r["route"] for r in table], return_inverse=True)[1]
    for kind in ({0: "normal", 2: "normal"}, {0: "normal", 2: "uniform"}, {0: "normal", 2: "positive"}):
        for draws in (512, 4096):
            m = Placed(np.log(number("clearance_min")), X, group, kind, draws)
            p = m.best(list(range(X.shape[1])), m.random)[0]
            k = X.shape[1]
            print(f"{'/'.join(kind.values()):16s} {draws} draws: log-likelihood {m.value(p):.5f}, exact there {m.exact(p):.5f}; coefficients", *(f"{x:.6f}" for x in p[:k]),
                  "; error", f"{np.exp(-p[k]):.6f}", "; spreads", *(f"{x:.6f}" for x in np.exp(p[k + 1:])), flush=True)


if __name__ == "__main__":
    {"accuracy": accuracy, "real": real, "fits": lambda: fits(int(sys.argv[2]), sys.argv[3])}[sys.argv[1]]()
