"""How many draws the multinomial logit with random parameters needs, and what the data can tell. Needs NumPy and SciPy.

Produces the numbers of section 7 of Docs/Maths.md that are measured and not derived:
  1. the error of the simulated log-likelihood by number of draws, categories and random coefficients,
  2. fits to simulated data with random constants or random coefficients of a variable, with one and with eight rows per unit.
The parts can be run apart: errors, panel, single and single-2000.
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from random_parameters_draws import normal_draws

DRAWS = (200, 500, 1000, 2000, 5000)


class Multinomial:
    """theta = (b of category 1, b of category 2, ..., Gamma row by row with logs on the diagonal). `random` holds (category, column) pairs,
    all normal. Without `correlated` only the diagonal of Gamma is estimated."""

    def __init__(self, X, y, C, random, unit, R, correlated=False):
        self.X, self.y, self.C, self.random, self.unit, self.R = X, y, C, random, unit, R
        self.K, self.units = len(random), unit.max() + 1
        self.at = [(k, l) for k in range(self.K) for l in range(k + 1) if correlated or k == l]
        self.w = normal_draws(self.units, R, self.K)
        self.d = (y[:, None] == np.arange(C)).astype(float)

    def factor(self, theta):
        L = np.zeros((self.K, self.K))
        for (k, l), v in zip(self.at, theta[self.X.shape[1] * (self.C - 1):]):
            L[k, l] = np.exp(np.clip(v, -50, 50)) if k == l else v
        return L

    def __call__(self, theta):
        n, p = self.X.shape
        L = self.factor(theta)
        B = theta[:p * (self.C - 1)].reshape(self.C - 1, p)
        eta = np.zeros((n, self.C, self.R))
        eta[:, 1:] = (self.X @ B.T)[:, :, None]
        a = self.w @ L.T
        for k, (c, j) in enumerate(self.random):
            eta[:, c] += self.X[:, j, None] * a[self.unit, :, k]
        log = eta - logsumexp(eta, axis=1, keepdims=True)
        total = np.zeros((self.units, self.R))
        np.add.at(total, self.unit, np.take_along_axis(log, self.y[:, None, None], 1)[:, 0])
        each = logsumexp(total, axis=1)
        pull = (self.d[:, :, None] - np.exp(log)) * np.exp(total - each[:, None])[self.unit][:, None]
        g = [(self.X.T @ pull[:, c].sum(1)) for c in range(1, self.C)]
        entries = [(self.X[:, self.random[k][1], None] * pull[:, self.random[k][0]] * self.w[self.unit, :, l]).sum() * (L[k, k] if k == l else 1)
                   for k, l in self.at]
        return -(each - np.log(self.R)).sum(), -np.r_[np.concatenate(g), entries]


def simulate(rng, X, B, random, L, unit):
    eta = np.column_stack([np.zeros(len(X)), X @ B.T])
    a = rng.normal(size=(unit.max() + 1, len(random))) @ L.T
    for k, (c, j) in enumerate(random):
        eta[:, c] += X[:, j] * a[unit, k]
    return (eta + rng.gumbel(size=eta.shape)).argmax(1)


def error(job):
    """Largest error of log L over six data sets of 600 rows, against 100,000 draws."""
    rows, C, K = job
    rng, units, n = np.random.default_rng(100 * rows + 10 * C + K), 600 // rows, 600
    unit = np.repeat(np.arange(units), rows)
    random = [(c, j) for j in range(1, 4) for c in range(1, C)][:K]
    sd = 0.8 if K < 5 else 0.6
    worst = np.zeros(len(DRAWS))
    for _ in range(6):
        X = np.column_stack([np.ones(n), rng.normal(size=(n, 3))])
        B = rng.normal(size=(C - 1, 4)) * 0.5
        y = simulate(rng, X, B, random, sd * np.eye(K), unit)

        def simulated(R):
            total, block = 0.0, max(1, 60000 // R)
            for first in range(0, units, block):
                rowsof = (unit >= first) & (unit < first + block)
                u, w = unit[rowsof] - first, normal_draws(min(block, units - first), R, K, first)
                eta = np.zeros((rowsof.sum(), C, R))
                eta[:, 1:] = (X[rowsof] @ B.T)[:, :, None]
                for k, (c, j) in enumerate(random):
                    eta[:, c] += X[rowsof, j, None] * sd * w[u, :, k]
                log = eta - logsumexp(eta, axis=1, keepdims=True)
                each = np.zeros((len(w), R))
                np.add.at(each, u, np.take_along_axis(log, y[rowsof][:, None, None], 1)[:, 0])
                total += (logsumexp(each, axis=1) - np.log(R)).sum()
            return total

        exact = simulated(100000)
        worst = np.maximum(worst, [abs(simulated(R) - exact) for R in DRAWS])
    return worst


def fit(f, b, start=(0.3, 1.0)):
    ends = []
    for s in start:
        theta = np.r_[b, [np.log(s) if k == l else 0.0 for k, l in f.at]]
        ends.append(minimize(f, theta, jac=True, method="BFGS", options=dict(gtol=1e-3, maxiter=80)))
    best = min(ends, key=lambda o: o.fun)
    theta, step = best.x, 1e-5
    H = np.array([(f(theta + step * e)[1] - f(theta - step * e)[1]) / (2 * step) for e in np.eye(len(theta))])
    H = (H + H.T) / 2
    d = np.sqrt(np.abs(np.diag(H)))
    smallest = np.linalg.eigvalsh(H / np.outer(d, d))[0] if d.min() > 0 else 0.0
    S = f.factor(theta) @ f.factor(theta).T
    sd = np.sqrt(np.diag(S))
    return -best.fun, theta, sd, (S[1, 0] / (sd[0] * sd[1]) if f.K > 1 else np.nan), smallest


CASES = {"constants": [(1, 0), (2, 0)], "variable": [(1, 1), (2, 1)]}


def recovery(job):
    kind, correlated, rows, R, seed = job
    rng, n = np.random.default_rng(500 + seed), 2400
    unit = np.arange(n) // rows
    X = np.column_stack([np.ones(n), rng.normal(size=n)])
    B, random = np.array([[0.3, 0.6], [-0.2, -0.4]]), CASES[kind]
    L = np.array([[1, 0], [0.5, np.sqrt(0.75)]]) if correlated else np.eye(2)
    y = simulate(rng, X, B, random, L, unit)
    log, theta, sd, rho, smallest = fit(Multinomial(X, y, 3, random, unit, R, correlated), B.ravel())
    return sd, rho, smallest


def errors(pool):
    sizes = [(rows, C, K) for rows in (1, 10) for C, K in ((3, 2), (4, 3), (3, 4), (5, 4), (6, 5))]
    print("Largest error of the simulated log-likelihood with", *DRAWS, "draws", flush=True)
    for (rows, C, K), e in zip(sizes, pool.map(error, sizes)):
        print(f"  rows per unit {rows:2d}, categories {C}, random coefficients {K}:", *(f"{x:.2f}" for x in e), flush=True)


def fits(pool, rows, R, cases=tuple((kind, tied) for kind in CASES for tied in (False, True)), data_sets=20):
    print(f"Three categories, 2,400 rows, {rows} per unit, {R} draws, true standard deviations 1, true correlation 0.5 if correlated", flush=True)
    for kind, tied in cases:
        r = list(pool.map(recovery, [(kind, tied, rows, R, seed) for seed in range(data_sets)]))
        sd, rho, smallest = (np.array([x[i] for x in r]) for i in range(3))
        q = np.quantile(sd, [0, 0.25, 0.5, 0.75, 1])
        tail = f", correlation median {np.median(rho):.2f}, root mean square error {np.sqrt(((rho - 0.5) ** 2).mean()):.2f}" if tied else ""
        print(f"  random {kind}, {'correlated' if tied else 'independent'}: sd min {q[0]:.2f}, quartiles {q[1]:.2f} {q[2]:.2f} {q[3]:.2f}, "
              f"max {q[4]:.2f}, data sets with one outside 0.5 to 2: {((sd < 0.5) | (sd > 2)).any(1).sum()} of {len(r)}, "
              f"with an eigenvalue below 1e-6: {(smallest < 1e-6).sum()}{tail}", flush=True)


if __name__ == "__main__":
    parts = {"errors": errors, "panel": lambda pool: fits(pool, 8, 500), "single": lambda pool: fits(pool, 1, 500), "single-2000": lambda pool: fits(pool, 1, 2000, [("constants", False)], 10)}
    with ProcessPoolExecutor(4) as pool:
        for part in sys.argv[1:] or parts:
            parts[part](pool)
