"""Checks the multinomial probit with random effects with SciPy's multivariate normal distribution. No package used here fits this model.

With normal random effects the utilities of all rows of a group are jointly normal. The probability of the choices of the group is then one
multivariate normal probability with 2 dimensions for each row, so neither the random effects nor the errors need their own integral. SciPy computes
it with the method of Genz, which is accurate to about 1e-4 of the probability here. The app's estimates are taken from oas-study.
    python3 probit_scipy.py <path to oas-study>
"""
import csv
import subprocess
import sys

import numpy as np
from scipy.stats import multivariate_normal

NAMES = ["Car", "Bus", "Train"]


def app(*options):
    text = subprocess.run([sys.argv[1], "fit", "data/commutes.csv", "multinomialProbit", *options], capture_output=True, text=True, check=True).stdout
    return {r[0]: float(r[1]) for r in csv.reader(text.splitlines()) if not r[0].startswith(("test", "ame", "warning"))}


def rows(outcome, variables):
    data = [r for r in csv.DictReader(open("data/commutes.csv")) if all(r[v] not in ("", "NA") for v in [outcome, "person", *variables])]
    return data


def log_probability(eta, y, cov):
    """eta: rows by 2, y: 0, 1 or 2, cov: the covariance of all utilities, row by row with 3 categories each."""
    n = len(y)
    full = np.column_stack([np.zeros(n), eta]).ravel()
    D = np.zeros((2 * n, 3 * n))
    for i in range(n):
        for k, other in enumerate(c for c in range(3) if c != y[i]):
            D[2 * i + k, 3 * i + other], D[2 * i + k, 3 * i + y[i]] = 1, -1
    S = D @ cov @ D.T
    values = [multivariate_normal.cdf(-D @ full, cov=S, maxpts=60000 * n, abseps=0, releps=1e-5) if n > 1
              else multivariate_normal.cdf(-D @ full, cov=S) for k in range(1 if n == 1 else 4)]
    return np.log(np.mean(values)), np.std(values) / np.mean(values) / np.sqrt(len(values))


def report(title, got, data, outcome, names, variables, sigma, group):
    """sigma(X): the covariance of the random parts of the rows of a group, as rows and categories after the base."""
    X = np.array([[1.0] + [float(r[v]) for v in variables] for r in data])
    B = np.array([[got[f"{c}: {v}"] for v in ["Constant", *variables]] for c in names[1:]])
    y, ids = np.array([names.index(r[outcome]) for r in data]), np.array([r["person"] if group else i for i, r in enumerate(data)])
    total, error, largest = 0, 0, 0
    for g in dict.fromkeys(ids):
        own = np.nonzero(ids == g)[0]
        n = len(own)
        cov = np.eye(3 * n) / 2
        at = np.array([3 * i + c for i in range(n) for c in (1, 2)])
        cov[np.ix_(at, at)] += sigma(X[own])
        value, e = log_probability(X[own] @ B.T, y[own], cov)
        total, error, largest = total + value, error + e * e, max(largest, n)
    print(f"{title}: {len(set(ids))} units of up to {largest} rows. Log-likelihood: app {got['loglik']:.6f}, SciPy {total:.6f}, "
          f"difference {got['loglik'] - total:.1e}, simulation error of SciPy {np.sqrt(error):.1e}", flush=True)


if __name__ == "__main__":
    data = rows("mode", ["distance_km"])
    got = app("mode", "none", "distance_km", "--base", "Car")
    report("Ordinary", got, data, "mode", NAMES, ["distance_km"], lambda X: np.zeros((2 * len(X),) * 2), False)

    got = app("mode", "person", "distance_km", "--base", "Car", "--effect", "Constant:Bus", "--effect", "Constant:Train")
    print({k: round(v, 5) for k, v in got.items()})
    s = [v for k, v in got.items() if k.startswith("sigma")]
    r = [v for k, v in got.items() if k.startswith("cor")][0]
    S = np.array([[s[0] ** 2, r * s[0] * s[1]], [r * s[0] * s[1], s[1] ** 2]])
    report("Random intercepts by person", got, data, "mode", NAMES, ["distance_km"], lambda X: np.tile(S, (len(X), len(X))), True)

    # Random parameters are simulated in the app, so its value comes closer with more draws.
    roads = ["Highway", "Arterial", "Local"]
    data = rows("road", ["distance_km"])
    for draws in ("500", "5000"):
        got = app("road", "none", "distance_km", "--base", "Highway", "--random", "distance_km:normal:Arterial", "--random", "distance_km:normal:Local", "--draws", draws)
        s = [v for k, v in got.items() if k.startswith("sigma")]
        report(f"Random parameters by row, {draws} draws", got, data, "road", roads, ["distance_km"],
               lambda X: np.kron(X[:, [1]] @ X[:, [1]].T, np.diag(np.square(s))), False)
