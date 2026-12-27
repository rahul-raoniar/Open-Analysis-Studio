"""How many draws random parameters need, and what goes wrong without a panel variable. Needs NumPy and SciPy.

Produces the tables and numbers of section 5 of Docs/Maths.md that are measured and not derived:
  1. the error of the simulated log-likelihood by number of draws and of random coefficients,
  2. a logit with a random constant, with one and with eight rows per unit,
  3. a Poisson model with three normal coefficients fitted exactly and with draws. This needs the bioChemists data
     used by Sarrias (2016) as a CSV file: python3 random_parameters_draws.py bioChemists.csv
"""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, gammaln, log_expit, logsumexp, ndtri

PRIMES = (2, 3, 5, 7, 11, 13, 17, 19)
DRAWS = (200, 500, 1000, 2000, 5000)


def halton(p, start, count):
    t = np.arange(start, start + count)
    value, place = np.zeros(count), 1 / p
    while t.any():
        value += place * (t % p)
        t //= p
        place /= p
    return value


def normal_draws(units, R, K, first=0):
    """Units first ... first + units - 1, eq. 86."""
    return np.stack([ndtri(halton(p, 101 + first * R, units * R)).reshape(units, R) for p in PRIMES[:K]], axis=2)


def error(job):
    """Largest error of the simulated log-likelihood over six data sets of 600 rows, for each number of draws."""
    rows, K = job
    rng = np.random.default_rng(100 * rows + K)
    units, sd = 600 // rows, 0.8 if K < 5 else 0.6
    v, weight = np.polynomial.hermite_e.hermegauss(120)
    worst = np.zeros(len(DRAWS))
    for _ in range(6):
        z, fixed = sd * rng.normal(size=(units, rows, K)), 0.7 * rng.normal(size=(units, rows))
        index = fixed + np.einsum("utk,uk->ut", z, rng.normal(size=(units, K)))
        sign = np.where(rng.uniform(size=index.shape) < expit(index), 1.0, -1.0)

        def simulated(R):
            total, block = 0.0, max(1, 60000 // R)
            for first in range(0, units, block):
                u = slice(first, min(units, first + block))
                eta = fixed[u][:, :, None] + np.einsum("utk,urk->utr", z[u], normal_draws(len(z[u]), R, K, first))
                total += (logsumexp(log_expit(sign[u][:, :, None] * eta).sum(1), axis=1) - np.log(R)).sum()
            return total

        if rows == 1:
            wide = np.sqrt((z[:, 0] ** 2).sum(1))
            p = expit(sign * (fixed + wide[:, None] * v)) @ (weight / weight.sum())
            exact = np.log(p).sum()
        else:
            exact = simulated(100000)
        worst = np.maximum(worst, [abs(simulated(R) - exact) for R in DRAWS])
    return worst


class Model:
    """Logit or Poisson with normal coefficients on the columns `random` of X. theta = (b, lambda)."""

    def __init__(self, X, y, random, unit, R, poisson):
        self.X, self.y, self.Z, self.unit, self.R, self.poisson = X, y[:, None], X[:, random], unit, R, poisson
        self.units = unit.max() + 1
        self.w = normal_draws(self.units, R, len(random))[unit]

    def __call__(self, theta):
        k = self.X.shape[1]
        scaled = self.Z * np.exp(np.clip(theta[k:], -50, 50))
        eta = (self.X @ theta[:k])[:, None] + np.einsum("ik,irk->ir", scaled, self.w)
        if self.poisson:
            mean = np.exp(np.minimum(eta, 600))
            row, slope = self.y * eta - mean - gammaln(self.y + 1), self.y - mean
        else:
            sign = 2 * self.y - 1
            row, slope = log_expit(sign * eta), sign * expit(-sign * eta)
        total = np.zeros((self.units, self.R))
        np.add.at(total, self.unit, row)
        log = logsumexp(total, axis=1)
        weighted = slope * np.exp(total - log[:, None])[self.unit]
        g = np.r_[self.X.T @ weighted.sum(1), np.einsum("ir,ik,irk->k", weighted, scaled, self.w)]
        return -(log - np.log(self.R)).sum(), -g


def exact_poisson(X, y, random):
    """Independent normal coefficients and single rows leave one integral, here on a fine fixed grid."""
    v = np.linspace(-9, 9, 241)
    log_weight = -v * v / 2 - np.log(2 * np.pi) / 2 + np.log(v[1] - v[0])
    k = X.shape[1]

    def f(theta):
        variance = X[:, random] ** 2 * np.exp(2 * theta[k:])
        wide = np.sqrt(variance.sum(1))[:, None]
        eta = (X @ theta[:k])[:, None] + wide * v
        mean = np.exp(np.minimum(eta, 600))
        row = y[:, None] * eta - mean - gammaln(y + 1)[:, None] + log_weight
        log = logsumexp(row, axis=1)
        weighted = np.exp(row - log[:, None]) * (y[:, None] - mean)
        return -log.sum(), -np.r_[X.T @ weighted.sum(1), (weighted @ v / wide[:, 0]) @ variance]

    return f


def fit(f, starts):
    best = min((minimize(f, s, jac=True, method="BFGS", options=dict(gtol=1e-5, maxiter=400)) for s in starts), key=lambda o: o.fun)
    theta, step = best.x, 1e-5
    H = np.array([(f(theta + step * e)[1] - f(theta - step * e)[1]) / (2 * step) for e in np.eye(len(theta))])
    with np.errstate(invalid="ignore"):
        return theta, -best.fun, np.sqrt(np.diag(np.linalg.inv((H + H.T) / 2)))


def constant(job):
    rows, R = job
    rng, n = np.random.default_rng(3), 2000
    X = np.column_stack([np.ones(n), rng.normal(size=n), rng.integers(0, 2, n)])
    unit = np.arange(n) // rows
    y = (X @ [-0.3, 0.8, 0.5] + rng.normal(size=unit.max() + 1)[unit] + rng.logistic(size=n) > 0).astype(float)
    theta, log, se = fit(Model(X, y, [0], unit, R, False), [np.r_[-0.3, 0.8, 0.5, np.log(s)] for s in (0.3, 1, 2)])
    return f"rows per unit {rows}, {R:5d} draws: log-likelihood {log:.3f}, sigma {np.exp(theta[3]):.3f}, standard error {np.exp(theta[3]) * se[3]:.3f}"


def example(job):
    path, R = job
    d = list(csv.DictReader(open(path)))
    X = np.array([[1, r["fem"] == "Women", r["mar"] == "Married", r["kid5"], r["phd"], r["ment"]] for r in d], float)
    y, random = np.array([float(r["art"]) for r in d]), [3, 4, 5]
    ordinary = minimize(lambda b: (np.exp(X @ b) - y * (X @ b)).sum(), np.r_[0.3, np.zeros(5)], jac=lambda b: X.T @ (np.exp(X @ b) - y), method="BFGS").x
    f = Model(X, y, random, np.arange(len(y)), R, True) if R else exact_poisson(X, y, random)
    theta, log, _ = fit(f, [np.r_[ordinary, np.log(s / np.sqrt((X[:, random] ** 2).mean(0)))] for s in (0.1, 0.5)])
    return f"{R or 'exact':>6}: log-likelihood {log:.3f}, means {theta[3:6].round(4)}, standard deviations {np.exp(theta[6:]).round(4)}"


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        sizes = [(rows, K) for rows in (1, 10) for K in (1, 3, 5, 8)]
        errors = pool.map(error, sizes)
        constants = pool.map(constant, [(rows, R) for rows in (1, 8) for R in (500, 1000)])
        examples = pool.map(example, [(sys.argv[1], R) for R in (0, 40, 500, 1000, 2000)]) if len(sys.argv) > 1 else []
        print("Largest error of the simulated log-likelihood with", *DRAWS, "draws")
        for (rows, K), e in zip(sizes, errors):
            print(f"  rows per unit {rows:2d}, random coefficients {K}:", *(f"{x:.2f}" for x in e))
        print("Logit with a random constant, true sigma 1", *constants, sep="\n  ")
        if len(sys.argv) > 1:
            print("Poisson model of Sarrias (2016, section 5.2)", *examples, sep="\n  ")
