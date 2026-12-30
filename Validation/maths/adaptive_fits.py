"""Fits with draws placed around each unit (adaptive_draws.py) against fits with ordinary draws. Needs NumPy and SciPy.

The places are found at the current estimates and then held fixed, so every climb is on a plain sum with exact derivatives. The places
are renewed after every few steps, until neither the log-likelihood nor the estimates change.
  python3 adaptive_fits.py <logit|poisson> <random coefficients> <independent|correlated> <units> <data set>
  python3 adaptive_fits.py peaks <logit|poisson> <random coefficients> <units> <data set> <draws>
"""
import sys
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, ndtri

from adaptive_draws import places, row_terms
from adaptive_shapes import FIRST, MOVES, mixture, renewed
from many_draws import uniforms


STEPS, LEAST = 10, 0.2


class Fit:
    """theta = (b, entries of the Cholesky factor row by row, logs on the diagonal). The first K columns of X are random, the last is not."""

    def __init__(self, family, X, y, K, tied, R, seed):
        self.family, self.X, self.y, self.K, self.R = family, X, y, K, R
        self.units, self.rows, self.k = X.shape
        self.at = [(i, j) for i in range(K) for j in range(i + 1) if tied or i == j]
        self.r, self.c = np.array(self.at).T
        self.z = ndtri(uniforms("sobol", self.units, R, K, 0, seed))
        self.w, self.weight = self.z, np.zeros((self.units, R))
        self.first = ndtri(uniforms(FIRST, self.units, 512, K, 0, 77))

    def parts(self, theta):
        L = np.zeros((self.K, self.K))
        L[self.r, self.c] = np.where(self.r == self.c, np.exp(np.minimum(theta[self.k:], 5)), theta[self.k:])
        return L, self.X @ theta[: self.k], self.X[:, :, : self.K] @ L

    def place(self, theta):
        _, fixed, load = self.parts(theta)
        m, C = places(self.family, load, fixed, self.y)
        for _ in range(MOVES):
            v, weight = mixture(self.first, m, C)
            g = np.empty(weight.shape)
            for u in np.array_split(np.arange(self.units), max(1, self.units * self.first.shape[1] // 50000)):
                eta = np.clip(fixed[u][:, :, None] + load[u] @ v[u].transpose(0, 2, 1), -500, 500)
                g[u] = row_terms(self.family, self.y[u][:, :, None], eta)[0].sum(1) + weight[u]
            m, C = renewed(g, v, m, C)
        self.w, self.weight = mixture(self.z, m, C)

    def __call__(self, theta):
        L, fixed, load = self.parts(theta)
        value, g, H = 0.0, np.zeros(self.k), np.zeros((self.K, self.K))
        for u in np.array_split(np.arange(self.units), max(1, self.units * self.R // 50000)):
            eta = np.clip(fixed[u][:, :, None] + load[u] @ self.w[u].transpose(0, 2, 1), -500, 500)
            row, slope, _ = row_terms(self.family, self.y[u][:, :, None], eta)
            each = row.sum(1) + self.weight[u]
            log = logsumexp(each, axis=1)
            pull = slope * np.exp(each - log[:, None])[:, None]
            value += (log - np.log(self.R)).sum()
            g += np.einsum("utk,ut->k", self.X[u], pull.sum(2))
            H += np.einsum("utk,utl->kl", self.X[u][:, :, : self.K], pull @ self.w[u])
        own = H[self.r, self.c] * np.where(self.r == self.c, L[self.r, self.c], 1)
        return -value, -np.r_[g, own]

    def effective(self, theta):
        _, fixed, load = self.parts(theta)
        fewest = np.inf
        for u in np.array_split(np.arange(self.units), max(1, self.units * self.R // 50000)):
            eta = np.clip(fixed[u][:, :, None] + load[u] @ self.w[u].transpose(0, 2, 1), -500, 500)
            each = row_terms(self.family, self.y[u][:, :, None], eta)[0].sum(1) + self.weight[u]
            fewest = min(fewest, np.exp(2 * logsumexp(each, axis=1) - logsumexp(2 * each, axis=1)).min())
        return fewest

    def climb(self, theta, adaptive):
        begin, last, rounds = time.time(), np.inf, 0
        inverse = None
        for rounds in range(1, 61 if adaptive else 2):
            if adaptive:
                self.place(theta)
            # Only a few steps with the same places: far from where they were found the draws no longer fit.
            old, path = theta, [theta]

            def watch(x):
                # A place where few draws carry some unit is not reached, only approached: halfway, and then with new places.
                if adaptive and self.effective(x) < LEAST * self.R:
                    path.append((path[-1] + x) / 2)
                    raise StopIteration
                path.append(x.copy())

            end = minimize(self, theta, jac=True, method="BFGS", callback=lambda xk: watch(xk),
                           options=dict(gtol=1e-3, maxiter=STEPS if adaptive else 400, hess_inv0=inverse))
            theta, inverse = path[-1], (end.hess_inv + end.hess_inv.T) / 2
            if np.linalg.eigvalsh(inverse)[0] <= 0:
                inverse = None
            if abs(end.fun - last) < 1e-3 and end.nit < STEPS and abs(theta - old).max() < 1e-2:
                break
            last = end.fun
        H = np.array([(self(theta + 1e-4 * e)[1] - self(theta - 1e-4 * e)[1]) / 2e-4 for e in np.eye(len(theta))])
        with np.errstate(invalid="ignore"):
            se = np.sqrt(np.diag(np.linalg.inv((H + H.T) / 2)))
        return theta, -end.fun, se, rounds, self.effective(theta), time.time() - begin


def sample(family, K, tied, units, seed):
    rng, rows, sd = np.random.default_rng([7, K, seed]), 10, (0.8 if family == "poisson" else 1.6) / np.sqrt(K)
    L = np.linalg.cholesky(sd**2 * ((1 - 0.4 * tied) * np.eye(K) + 0.4 * tied))
    X = rng.normal(size=(units, rows, K + 1))
    X[:, :, 0] = 1
    b = np.r_[0.4 if family == "poisson" else 0.2, [0.3] * (K - 1), 0.5]
    eta = X @ b + np.einsum("utk,uk->ut", X[:, :, :K], rng.normal(size=(units, K)) @ L.T)
    y = (rng.poisson(np.exp(eta)) if family == "poisson" else rng.uniform(size=eta.shape) < 1 / (1 + np.exp(-eta))).astype(float)
    at = [(i, j) for i in range(K) for j in range(i + 1) if tied or i == j]
    truth = np.r_[b, [np.log(L[i, i]) if i == j else L[i, j] for i, j in at]]
    return X, y, truth, at


def peaks(family, K, units, seed, R):
    """Climbs from no correlation and from correlations of 0.6 with random signs: do they end at the same place?"""
    X, y, truth, at = sample(family, K, True, units, seed)
    rng, sd, ends = np.random.default_rng([3, K, seed]), (0.8 if family == "poisson" else 1.6) / np.sqrt(K), []
    for adaptive in (True, False):
        for start in range(7):
            sign = rng.choice([-1, 1], K)
            L = sd * np.linalg.cholesky(np.eye(K) if start == 0 else 0.4 * np.eye(K) + 0.6 * np.outer(sign, sign))
            theta = np.r_[truth[: K + 1], [np.log(L[i, i]) if i == j else L[i, j] for i, j in at]]
            ends.append(Fit(family, X, y, K, True, R, 1).climb(theta, adaptive)[1])
        print(f"{family}, {K} correlated, {units} units, data set {seed}, {R} draws {'around each unit' if adaptive else 'ordinary'}: from no correlation {ends[0]:.3f}, "
              f"from six sign patterns {' '.join(f'{e - ends[0]:+.3f}' for e in ends[1:])}", flush=True)
        ends = []


if __name__ == "__main__":
    if sys.argv[1] == "peaks":
        peaks(sys.argv[2], *map(int, sys.argv[3:]))
        sys.exit()
    family, K, tied, units, seed = sys.argv[1], int(sys.argv[2]), sys.argv[3] == "correlated", int(sys.argv[4]), int(sys.argv[5])
    X, y, truth, at = sample(family, K, tied, units, seed)
    best, value, se, *_ = Fit(family, X, y, K, tied, 4096, 101).climb(truth, True)
    print(f"{family}, {K} {'correlated' if tied else 'independent'} coefficients, {units} units, data set {seed}: largest standard error {np.nanmax(se):.2f}")
    for adaptive, R, s in ((True, 512, 1), (True, 512, 2), (True, 1024, 1), (True, 1024, 2), (False, 512, 1), (False, 2048, 1)):
        theta, v, e, rounds, fewest, seconds = Fit(family, X, y, K, tied, R, s).climb(truth, adaptive)
        moved = abs(theta - best) / se
        print(f"    {'around each unit' if adaptive else 'ordinary        '} {R:5d} draws: log L {v - value:+8.3f}, estimates move {np.sqrt((moved**2).mean()):.3f} (most {moved.max():.3f}) "
              f"standard errors, standard errors {(e / se).min():.2f} to {(e / se).max():.2f} times, fewest effective {fewest:.1f}, rounds {rounds}, {seconds:.0f} s", flush=True)
