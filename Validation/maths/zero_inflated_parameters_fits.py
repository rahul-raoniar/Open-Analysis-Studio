"""How many draws random parameters of zero-inflated counts need, and what the data can tell: the tables in section 16 of Docs/Maths.md.

Maximum simulated likelihood with (178) and (179), normal coefficients, with Halton draws (86) or draws placed around each unit (121) to (125).
Needs NumPy and SciPy.
  python3 zero_inflated_parameters_fits.py draws [usual|hard]   error of the simulated log-likelihood
  python3 zero_inflated_parameters_fits.py clinics              against the exact fit of data/clinic_visits.csv
  python3 zero_inflated_parameters_fits.py fits <data sets> <case> [workers]
"""
import csv
import os
import sys
from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize
from scipy.special import digamma, expit, gammaln, logsumexp, ndtri

from adaptive_draws import WIDER
from adaptive_shapes import mixture, renewed
from many_draws import uniforms


def row(y, eta, zeta, r):
    """The log-likelihood of a row, its derivatives in both indices and in r, and the second one in the count index: (148) to (150)."""
    mu = np.exp(np.clip(eta, -500, 500))
    if r is None:
        c, c1, c2, cr = y * eta - mu - gammaln(y + 1), y - mu, -mu, 0.0
    else:
        v = np.exp(-r)
        log = np.logaddexp(0, eta + r)
        c = gammaln(y + v) - gammaln(v) - gammaln(y + 1) + y * (eta + r - log) - v * log
        share = expit(-eta - r)
        c1, c2 = (y - mu) * share, -mu * (1 + y / v) * share**2
        cr = -v * (digamma(y + v) - digamma(v) - log + (mu - y) / (v + mu))
    zero = y == 0
    R = np.where(zero, expit(zeta - c), 0.0)
    l = np.where(zero, np.logaddexp(zeta, c), c) - np.logaddexp(0, zeta)
    return l, (1 - R) * c1, R - expit(zeta), (1 - R) * cr, (1 - R) * c2 + R * (1 - R) * c1**2


class Model:
    """theta = (b, g, r for NB2, entries of the factor). The first K columns of X have random coefficients."""

    def __init__(self, X, T, y, offset, there, K, isNB2, isCorrelated, kind, R, seed=1):
        self.X, self.T, self.y, self.offset, self.there, self.K, self.isNB2, self.R = X, T, y, offset, there, K, isNB2, R
        self.units, self.rows, self.k = X.shape
        self.h, self.kind = T.shape[2], kind
        self.at = [(i, j) for i in range(K) for j in range(i + 1) if isCorrelated or i == j]
        self.i, self.j = np.array(self.at).T
        if kind == "halton":
            u = uniforms("halton", self.units * R + 100, 1, K)[100:].reshape(self.units, R, K)
        else:
            u = uniforms("sobol", self.units, R, K, 0, seed)
        self.z = ndtri(u)
        self.w, self.weight = self.z, np.zeros((self.units, R))
        if kind == "placed":
            self.first = ndtri(uniforms("scrambled", self.units, 512, K, 0, 77))
        self.pieces = np.array_split(np.arange(self.units), max(1, self.units * self.rows * R // 300000))

    def parts(self, theta):
        k, h = self.k, self.h
        F = np.zeros((self.K, self.K))
        F[self.i, self.j] = np.where(self.i == self.j, np.exp(np.clip(theta[k + h + self.isNB2:], -30, 5)), theta[k + h + self.isNB2:])
        return F, self.X @ theta[:k] + self.offset, self.T @ theta[k:k + h], theta[k + h] if self.isNB2 else None

    def heights(self, theta, w, weight):
        F, fixed, zeta, r = self.parts(theta)
        load, g = self.X[:, :, :self.K] @ F, np.empty(w.shape[:2])
        for u in self.pieces:
            l = row(self.y[u][:, :, None], fixed[u][:, :, None] + load[u] @ w[u].transpose(0, 2, 1), zeta[u][:, :, None], r)[0]
            g[u] = (l * self.there[u][:, :, None]).sum(1) + weight[u]
        return g

    def place(self, theta):
        if self.kind != "placed":
            return
        F, fixed, zeta, r = self.parts(theta)
        load, v = self.X[:, :, :self.K] @ F, np.zeros((self.units, self.K))
        height = lambda v: (row(self.y, fixed + np.einsum("utk,uk->ut", load, v), zeta, r)[0] * self.there).sum(1) - (v * v).sum(1) / 2
        now = height(v)
        for _ in range(100):
            _, one, _, _, two = row(self.y, fixed + np.einsum("utk,uk->ut", load, v), zeta, r)
            H = np.einsum("utk,ut,utl->ukl", load, np.maximum(-two, 0) * self.there, load) + np.eye(self.K)
            step = np.linalg.solve(H, (np.einsum("utk,ut->uk", load, one * self.there) - v)[:, :, None])[:, :, 0]
            share = np.ones(self.units)
            for _ in range(30):
                new = height(v + share[:, None] * step)
                worse = ~(new >= now - 1e-12)
                if not worse.any():
                    break
                share[worse] /= 2
            share[worse] = 0
            v, now = v + share[:, None] * step, np.where(worse, now, new)
            if abs(share[:, None] * step).max() < 1e-8:
                break
        m, C = v, WIDER * np.linalg.cholesky(np.linalg.inv(H))
        for _ in range(2):
            v, weight = mixture(self.first, m, C)
            m, C = renewed(self.heights(theta, v, weight), v, m, C)
        self.w, self.weight = mixture(self.z, m, C)

    def value(self, theta):
        g = self.heights(theta, self.w, self.weight)
        return (logsumexp(g, axis=1) - np.log(self.R)).sum()

    def effective(self, theta):
        g = self.heights(theta, self.w, self.weight)
        return np.exp(2 * logsumexp(g, axis=1) - logsumexp(2 * g, axis=1))

    def __call__(self, theta):
        F, fixed, zeta, r = self.parts(theta)
        load, total, G = self.X[:, :, :self.K] @ F, 0.0, np.zeros(len(theta))
        S = np.zeros((self.K, self.K))
        for u in self.pieces:
            l, one, two, three, _ = row(self.y[u][:, :, None], fixed[u][:, :, None] + load[u] @ self.w[u].transpose(0, 2, 1), zeta[u][:, :, None], r)
            on = self.there[u][:, :, None]
            g = (l * on).sum(1) + self.weight[u]
            log = logsumexp(g, axis=1)
            total += (log - np.log(self.R)).sum()
            p = np.exp(g - log[:, None])[:, None] * on
            G[:self.k] += np.einsum("utk,ut->k", self.X[u], (one * p).sum(2))
            G[self.k:self.k + self.h] += np.einsum("utk,ut->k", self.T[u], (two * p).sum(2))
            if self.isNB2:
                G[self.k + self.h] += (three * p).sum()
            S += np.einsum("utk,utl->kl", self.X[u][:, :, :self.K], (one * p) @ self.w[u])
        G[self.k + self.h + self.isNB2:] = S[self.i, self.j] * np.where(self.i == self.j, F[self.i, self.j], 1)
        return -total, -G

    def climb(self, theta):
        last = -np.inf
        for _ in range(25 if self.kind == "placed" else 1):
            self.place(theta)
            found = minimize(self, theta, jac=True, method="BFGS", options=dict(gtol=1e-4 * self.units**0.5, maxiter=300))
            theta = found.x
            if abs(-found.fun - last) < 1e-3:
                break
            last = -found.fun
        H = np.array([(self(theta + 1e-4 * e)[1] - self(theta - 1e-4 * e)[1]) / 2e-4 for e in np.eye(len(theta))])
        return theta, -found.fun, (H + H.T) / 2


B, G, LOG_ALPHA = np.array([1, 0.4, 0.3]), np.array([-0.6, 0.5]), np.log(0.5)


def simulate(seed, units, rows, sd, isNB2, b=B):
    """A constant, a number and a yes/no variable for the count, a constant and another number for the extra zeros. sd: constant, number, yes/no."""
    rng = np.random.default_rng([16, seed])
    X = np.stack([np.ones((units, rows)), rng.normal(size=(units, rows)), (rng.random((units, rows)) < 0.5).astype(float)], -1)
    T = np.stack([np.ones((units, rows)), rng.normal(size=(units, rows))], -1)
    eta = X @ b + np.einsum("utk,uk->ut", X, rng.normal(size=(units, 3)) * np.array(sd))
    mean = np.exp(eta) * (rng.gamma(2, 0.5, size=eta.shape) if isNB2 else 1)
    y = rng.poisson(mean) * (rng.random(eta.shape) > expit(T @ G))
    return X, T, y.astype(float)


# Name, units, rows of each, standard deviations of the constant, the number and the yes/no variable, NB2, kind of draws, number of draws.
CASES = [
    ("Poisson, single rows, number", 1500, 1, (0, 0.4, 0), False, "halton", 500),
    ("Poisson, single rows, constant and number", 1500, 1, (0.5, 0.4, 0), False, "halton", 500),
    ("NB2, single rows, number", 1500, 1, (0, 0.4, 0), True, "halton", 500),
    ("NB2, single rows, constant", 1500, 1, (0.5, 0, 0), True, "halton", 500),
    ("Poisson, 100 units, constant and number", 100, 10, (0.5, 0.4, 0), False, "halton", 500),
    ("Poisson, 100 units, constant and number", 100, 10, (0.5, 0.4, 0), False, "placed", 512),
    ("NB2, 100 units, constant and number", 100, 10, (0.5, 0.4, 0), True, "halton", 500),
    ("NB2, 100 units, constant and number", 100, 10, (0.5, 0.4, 0), True, "placed", 512),
    ("Poisson, 20 units, constant and number", 20, 20, (0.5, 0.4, 0), False, "placed", 512),
    ("Poisson, 100 units, all three", 100, 10, (0.5, 0.4, 0.4), False, "placed", 512),
    ("Poisson, single rows, number", 1500, 1, (0, 0.4, 0), False, "placed", 512),
    ("Poisson, single rows, constant and number", 1500, 1, (0.5, 0.4, 0), False, "placed", 512),
]


def fit(job):
    np.seterr(over="ignore", invalid="ignore")
    seed, number = job
    name, units, rows, sd, isNB2, kind, R = CASES[number]
    X, T, y = simulate(seed, units, rows, sd, isNB2)
    order = [k for k in range(3) if sd[k]] + [k for k in range(3) if not sd[k]]
    K = sum(s > 0 for s in sd)
    model = Model(X[:, :, order], T, y, np.zeros(y.shape), np.ones(y.shape), K, int(isNB2), False, kind, R)
    truth = np.r_[B[order], G, [LOG_ALPHA] * isNB2, np.log([s for s in sd if s])]
    best = None
    for size in (0.15, 0.5):
        start = np.r_[[np.log(y[y > 0].mean()) if k == 0 else 0 for k in order], -1, 0, [np.log(0.3)] * isNB2, [np.log(size)] * K]
        end = model.climb(start)
        if best is None or end[1] > best[1]:
            best = end
    theta, value, H = best
    edge = (np.exp(theta[-K:]) < 0.02).any() or isNB2 and theta[5] < -6 or theta[3] < -8
    try:
        se = np.sqrt(np.diag(np.linalg.inv(H)))
    except np.linalg.LinAlgError:
        se = np.full(len(theta), np.nan)
    scaled = np.linalg.eigvalsh(H / np.sqrt(np.outer(np.abs(np.diag(H)), np.abs(np.diag(H)))))[0]
    if edge or not np.isfinite(se).all() or scaled < 1e-6:
        return None
    return theta, se, truth, model.effective(theta).min()


def fits(sets, number, workers):
    name, units, rows, sd, isNB2, kind, R = CASES[number]
    with Pool(workers) as pool:
        done = [f for f in pool.imap(fit, [(s, number) for s in range(sets)]) if f]
    theta, se, truth = (np.array([f[i] for f in done]) for i in range(3))
    cover = 100 * (abs(theta - truth) <= 1.96 * se).mean(0)
    K = sum(s > 0 for s in sd)
    c = 5 + isNB2
    print(f"{name}, {kind} {R}: {len(done)} of {sets}; coefficients cover {cover[:5].min():.0f}% to {cover[:5].max():.0f}%, "
          f"largest bias {abs((theta[:, :5].mean(0) - truth[0, :5]) / theta[:, :5].std(0)).max():.2f} sd; "
          + (f"alpha {np.exp(np.median(theta[:, 5])):.2f} {cover[5]:.0f}%, largest se of its log {se[:, 5].max():.1f}; " if isNB2 else "")
          + "sd " + ", ".join(f"{np.exp(theta[:, k]).mean():.2f} (true {np.exp(truth[0, k]):.2f}) {cover[k]:.0f}%, se/spread {np.median(se[:, k]) / theta[:, k].std():.2f}" for k in range(c, c + K))
          + f"; fewest effective draws {min(f[3] for f in done):.1f}, middle {np.median([f[3] for f in done]):.0f}", flush=True)


def grid(X, T, y, theta, K, isNB2):
    """The exact integral for one or two random coefficients. An even grid is halved around the points that matter until the sum settles.

    A unit with a count of 100,000 has a peak far narrower than the first steps, and may fall between their points. So points are kept as long as
    they lie no further below the highest than the height can change from one point to the next, and 40.
    """
    F, fixed, zeta, r = Model(X, T, y, np.zeros(y.shape), np.ones(y.shape), K, isNB2, False, "sobol", 2).parts(theta)
    near, total = np.stack(np.meshgrid(*[(-1, 0, 1)] * K, indexing="ij"), -1).reshape(-1, K), 0.0
    for u in range(len(y)):
        def height(v):
            return np.concatenate([row(y[u][:, None], fixed[u][:, None] + X[u][:, :K] @ F @ p.T, zeta[u][:, None], r)[0].sum(0) - (p * p).sum(1) / 2
                                   for p in np.array_split(v, len(v) // 100000 + 1)])
        curve = 1 + y[u].sum() * ((X[u][:, :K] @ F) ** 2).sum(1).max()
        step, last = 0.08, np.inf
        axis = np.arange(-100, 101) * step
        v = np.stack(np.meshgrid(*[axis] * K, indexing="ij"), -1).reshape(-1, K)
        for turn in range(16):
            l = height(v)
            now = logsumexp(l) + K * np.log(step / np.sqrt(2 * np.pi))
            if step < 1 / np.sqrt(curve) and abs(now - last) < 1e-6:
                break
            last, step = now, step / 2
            keep = v[l > l.max() - 40 - curve * K * (2 * step) ** 2]
            v = np.unique(np.round((keep[:, None] + near * step).reshape(-1, K) / step).astype(np.int64), axis=0) * step
        else:
            raise ValueError("the grid did not settle")
        total += now
    return total


def draws():
    np.seterr(over="ignore", invalid="ignore")
    part = [a == "hard" for a in sys.argv[2:]] or (False, True)
    kinds = [("halton", 500), ("halton", 2000), ("placed", 512), ("placed", 1024)]
    for hard in part:
        for isNB2 in (False, True):
            for sd in ((0, 0.4, 0), (0.5, 0.4, 0), (0.5, 0.4, 0.4)):
                errors, fewest = [], []
                K = sum(s > 0 for s in sd)
                order = [k for k in range(3) if sd[k]] + [k for k in range(3) if not sd[k]]
                for seed in range(3):
                    # Hard: large counts among many zeros, and coefficients that differ a lot.
                    big, b, g = tuple(3 * s for s in sd) if hard else sd, B + np.array([1.0, 0, 0]) * hard, G
                    X, T, y = simulate(900 + seed, 100, 10, big, isNB2, b)
                    X = X[:, :, order]
                    theta = np.r_[b[order], g, [LOG_ALPHA] * isNB2, np.log([s for s in big if s])]
                    if K < 3:
                        exact = grid(X, T, y, theta, K, int(isNB2))
                    else:
                        m = Model(X, T, y, np.zeros(y.shape), np.ones(y.shape), K, int(isNB2), False, "placed", 32768, 9)
                        m.place(theta)
                        exact = m.value(theta)
                    line = []
                    for kind, R in kinds:
                        m = Model(X, T, y, np.zeros(y.shape), np.ones(y.shape), K, int(isNB2), False, kind, R)
                        m.place(theta)
                        line.append(m.value(theta) - exact)
                        fewest.append(m.effective(theta).min())
                    errors.append(line)
                size = np.sqrt((np.array(errors) ** 2).mean(0))
                few = np.array(fewest).reshape(3, -1).min(0)
                print(f"{'hard' if hard else 'usual'}, {'NB2' if isNB2 else 'Poisson'}, {K} random: "
                      + "; ".join(f"{k} {R}: {e:.3f} (fewest effective {f:.0f})" for (k, R), e, f in zip(kinds, size, few)), flush=True)


def clinics():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "clinic_visits.csv")) as f:
        D = list(csv.DictReader(f))
    names = sorted({d["clinic"] for d in D})
    most = max(sum(d["clinic"] == n for d in D) for n in names)
    X, T, y, o, there = (np.zeros((len(names), most) + s) for s in ((3,), (2,), (), (), ()))
    for u, n in enumerate(names):
        for t, d in enumerate(d for d in D if d["clinic"] == n):
            X[u, t], T[u, t] = (1, float(d["age_score"]), d["plan"] == "Plus"), (1, float(d["distance_score"]))
            y[u, t], o[u, t], there[u, t] = float(d["visits"]), np.log(float(d["months"])), 1
    print("exact, by section 15: log L -2711.226278")
    for isCorrelated, exact in ((False, -2711.226278), (True, -2710.609498)):
        for kind, R in (("halton", 500), ("halton", 5000), ("placed", 512), ("placed", 4096)):
            m = Model(X, T, y, o, there, 2, 0, isCorrelated, kind, R)
            start = np.r_[-0.5, 0.3, 0.2, -0.5, 0.4, [np.log(0.5), np.log(0.4)] if not isCorrelated else [np.log(0.5), 0, np.log(0.4)]]
            theta, value, H = m.climb(start)
            print(f"{'correlated' if isCorrelated else 'independent'}, {kind} {R}: log L {value:.4f} ({value - exact:+.4f}); estimates {np.round(theta, 4)}; "
                  f"standard errors {np.round(np.sqrt(np.diag(np.linalg.inv(H))), 4)}; fewest effective {m.effective(theta).min():.1f}", flush=True)


def check():
    """The gradient against differences, for both kinds of model."""
    for isNB2 in (0, 1):
        X, T, y = simulate(1, 12, 5, (0.5, 0.4, 0), bool(isNB2))
        m = Model(X, T, y, np.zeros(y.shape), np.ones(y.shape), 2, isNB2, True, "placed", 64)
        theta = np.r_[B, G, [LOG_ALPHA] * isNB2, -0.7, 0.1, -0.9]
        m.place(theta)
        numeric = [(m(theta + 1e-5 * e)[0] - m(theta - 1e-5 * e)[0]) / 2e-5 for e in np.eye(len(theta))]
        print("gradient, largest difference", abs(np.array(numeric) - m(theta)[1]).max())


if __name__ == "__main__":
    {"draws": draws, "clinics": clinics, "check": check}[sys.argv[1]]() if sys.argv[1] != "fits" else fits(int(sys.argv[2]), int(sys.argv[3]) - 1, int(sys.argv[4]) if len(sys.argv) > 4 else 3)
