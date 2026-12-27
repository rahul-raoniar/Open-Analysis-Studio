"""How many draws correlated random parameters need, and how well the correlations are found. Needs NumPy and SciPy.

Produces the numbers of section 6 of Docs/Maths.md that are measured and not derived:
  1. the error of the simulated log-likelihood by number of draws and of coefficients, and by the order of the coefficients,
  2. a panel logit with 2 to 5 correlated coefficients, fitted to simulated data,
  3. a Poisson model with three correlated coefficients fitted exactly and with draws. This needs the bioChemists data
     used by Sarrias (2016) as a CSV file: python3 correlated_parameters_draws.py bioChemists.csv
"""
import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, gammaln, log_expit, logsumexp

from random_parameters_draws import normal_draws

DRAWS = (200, 500, 1000, 2000, 5000)


def equal(K, sd, rho):
    """The Cholesky factor of equal standard deviations and correlations."""
    return np.linalg.cholesky(sd**2 * ((1 - rho) * np.eye(K) + rho))


def error(job):
    """Largest error of log L over six data sets of 60 units with ten rows, and the largest change when the order is reversed."""
    K, rho = job
    rng, units, rows = np.random.default_rng(1000 + K), 60, 10
    L = equal(K, 0.8 if K < 5 else 0.6, rho)
    worst, order = np.zeros(len(DRAWS)), np.zeros(len(DRAWS))
    for _ in range(6):
        z, fixed = rng.normal(size=(units, rows, K)), 0.7 * rng.normal(size=(units, rows))
        sign = np.where(rng.uniform(size=fixed.shape) < expit(fixed + np.einsum("utk,uk->ut", z, rng.normal(size=(units, K)) @ L.T)), 1.0, -1.0)

        def simulated(R, z):
            total, block = 0.0, max(1, 60000 // R)
            for first in range(0, units, block):
                u = slice(first, min(units, first + block))
                eta = fixed[u][:, :, None] + np.einsum("utk,urk->utr", z[u] @ L, normal_draws(len(z[u]), R, K, first))
                total += (logsumexp(log_expit(sign[u][:, :, None] * eta).sum(1), axis=1) - np.log(R)).sum()
            return total

        exact, values = simulated(100000, z), np.array([simulated(R, z) for R in DRAWS])
        worst = np.maximum(worst, abs(values - exact))
        order = np.maximum(order, abs(values - [simulated(R, z[:, :, ::-1]) for R in DRAWS]))
    return worst, order


class Correlated:
    """Logit or Poisson with correlated normal coefficients on the columns `random` of X. theta = (b, Gamma row by row, logs on the diagonal)."""

    def __init__(self, X, y, random, unit, R, poisson):
        self.X, self.y, self.Z, self.unit, self.R, self.poisson = X, y[:, None], X[:, random], unit, R, poisson
        self.K, self.units = len(random), unit.max() + 1
        self.at = np.tril_indices(self.K)
        self.w = normal_draws(self.units, R, self.K)

    def factor(self, theta):
        L = np.zeros((self.K, self.K))
        L[self.at] = theta[self.X.shape[1]:]
        d = np.diag_indices(self.K)
        L[d] = np.exp(np.clip(L[d], -50, 50))
        return L

    def row(self, eta):
        if self.poisson:
            mean = np.exp(np.minimum(eta, 600))
            return self.y * eta - mean - gammaln(self.y + 1), self.y - mean
        sign = 2 * self.y - 1
        return log_expit(sign * eta), sign * expit(-sign * eta)

    def chain(self, g, L):
        """From the derivatives in the entries of Gamma to those in theta."""
        g = np.where(np.eye(self.K, dtype=bool), g * L, g)
        return g[self.at]

    def __call__(self, theta):
        L, k = self.factor(theta), self.X.shape[1]
        eta = (self.X @ theta[:k])[:, None] + np.einsum("ik,irk->ir", self.Z @ L, self.w[self.unit])
        row, slope = self.row(eta)
        total = np.zeros((self.units, self.R))
        np.add.at(total, self.unit, row)
        log = logsumexp(total, axis=1)
        weighted = slope * np.exp(total - log[:, None])[self.unit]
        cross = np.einsum("ik,il->kl", self.Z, np.einsum("ir,irl->il", weighted, self.w[self.unit]))
        return -(log - np.log(self.R)).sum(), -np.r_[self.X.T @ weighted.sum(1), self.chain(cross, L)]


class Exact(Correlated):
    """Single rows leave one integral, whose width is the square root of z' Sigma z."""

    def __init__(self, X, y, random):
        super().__init__(X, y, random, np.arange(len(y)), 1, True)
        self.v = np.linspace(-9, 9, 241)
        self.log_weight = -self.v**2 / 2 - np.log(2 * np.pi) / 2 + np.log(self.v[1] - self.v[0])

    def __call__(self, theta):
        L, k = self.factor(theta), self.X.shape[1]
        side = self.Z @ L
        wide = np.sqrt((side**2).sum(1))
        row, slope = self.row((self.X @ theta[:k])[:, None] + wide[:, None] * self.v)
        row += self.log_weight
        log = logsumexp(row, axis=1)
        weighted = np.exp(row - log[:, None]) * slope
        cross = np.einsum("ik,il->kl", self.Z, side * (weighted @ self.v / wide)[:, None])
        return -log.sum(), -np.r_[self.X.T @ weighted.sum(1), self.chain(cross, L)]


def describe(model, theta):
    S = model.factor(theta) @ model.factor(theta).T
    sd = np.sqrt(np.diag(S))
    return sd, (S / np.outer(sd, sd))[np.tril_indices(model.K, -1)]


def climb(f, starts):
    ends = [minimize(f, s, jac=True, method="BFGS", options=dict(gtol=1e-4, maxiter=500)) for s in starts]
    return min(ends, key=lambda o: o.fun)


def start(X, random, b, share):
    K = len(random)
    L = np.zeros((K, K))
    np.fill_diagonal(L, np.log(share / np.sqrt((X[:, random] ** 2).mean(0))))
    return np.r_[b, L[np.tril_indices(K)]]


def recovery(job):
    K, units, seed = job
    rng, rows, rho = np.random.default_rng(7000 + seed), 10, 0.5
    n = units * rows
    X, unit = np.column_stack([np.ones(n), rng.normal(size=(n, K))]), np.repeat(np.arange(units), rows)
    random = list(range(1, K + 1))
    eta = -0.3 + X[:, 1:].sum(1) * 0.5 + np.einsum("ik,ik->i", X[:, 1:], (rng.normal(size=(units, K)) @ equal(K, 0.8, rho).T)[unit])
    f = Correlated(X, (rng.uniform(size=n) < expit(eta)).astype(float), random, unit, 500, False)
    clock = time.time()
    end = climb(f, [start(X, random, np.r_[-0.3, np.full(K, 0.5)], 0.5)])
    sd, cor = describe(f, end.x)
    return cor, abs(cor).max(), sd, time.time() - clock


def example(job):
    path, R = job
    d = list(csv.DictReader(open(path)))
    X = np.array([[1, r["fem"] == "Women", r["mar"] == "Married", r["kid5"], r["phd"], r["ment"]] for r in d], float)
    y, random = np.array([float(r["art"]) for r in d]), [3, 4, 5]
    b = minimize(lambda b: (np.exp(X @ b) - y * (X @ b)).sum(), np.r_[0.3, np.zeros(5)], jac=lambda b: X.T @ (np.exp(X @ b) - y), method="BFGS").x
    f = Correlated(X, y, random, np.arange(len(y)), R, True) if R else Exact(X, y, random)
    # In units of one over the root mean square, or BFGS makes slow progress.
    size = np.sqrt((X**2).mean(0))
    X_scaled = X / size
    f = Correlated(X_scaled, y, random, np.arange(len(y)), R, True) if R else Exact(X_scaled, y, random)
    rng, starts = np.random.default_rng(1), [start(X_scaled, random, b * size, s) for s in (0.1, 0.3, 0.6)]
    starts += [s + np.r_[np.zeros(6), rng.normal(0, 0.3, 6)] for s in starts]
    end = climb(f, starts)
    sd, cor = describe(f, end.x)
    return f"{R or 'exact':>6}: log-likelihood {-end.fun:.3f}, means {(end.x[3:6] / size[3:]).round(4)}, standard deviations {(sd / size[3:]).round(4)}, correlations {cor.round(3)}"


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        kinds = [(K, rho) for K in (2, 3, 4, 5) for rho in (0, 0.5)]
        errors = pool.map(error, kinds)
        fits = [(K, units, seed) for K in (5, 4, 3, 2) for units in (100, 300) for seed in range(10)]
        found = pool.map(recovery, fits)
        examples = pool.map(example, [(sys.argv[1], R) for R in (0, 40, 500, 2000)]) if len(sys.argv) > 1 else []
        print("Largest error of the simulated log-likelihood, and largest change with the order reversed, with", *DRAWS, "draws")
        for (K, rho), (e, o) in zip(kinds, errors):
            print(f"  {K} coefficients, correlation {rho}:", *(f"{x:.2f}" for x in e), " order", *(f"{x:.2f}" for x in o))
        print("Panel logit, 10 rows per unit, true correlations 0.5, 10 data sets each, 500 draws", flush=True)
        results = dict(zip(fits, found))
        for K in (2, 3, 4, 5):
            for units in (100, 300):
                r = [results[K, units, s] for s in range(10)]
                cor = np.concatenate([x[0] for x in r])
                print(f"  {K} coefficients, {units} units: mean correlation {cor.mean():.2f}, root mean square error {np.sqrt(((cor - 0.5) ** 2).mean()):.2f}, "
                      f"mean standard deviation {np.mean([x[2] for x in r]):.2f}, data sets with one above 0.95: {sum(x[1] > 0.95 for x in r)}, {np.mean([x[3] for x in r]):.0f} s a fit", flush=True)
        if len(sys.argv) > 1:
            print("Poisson model of Sarrias (2016, pp. 19-21)", *examples, sep="\n  ")
