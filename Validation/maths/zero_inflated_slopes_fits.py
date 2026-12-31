"""How well random slopes of zero-inflated counts can be estimated: the table in section 15 of Docs/Maths.md. Needs NumPy and SciPy.

Maximum likelihood with (169) and (170) on simulated data. The integral is an even grid placed around the mean of each
group's random effects given its data, as wide as their covariance. The grid is placed again until the result settles.
    python3 zero_inflated_slopes_fits.py [data sets] [cases, counted from 1...]
"""
import sys
from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln

from zero_inflated_slopes_grid import exp, softplus

ROWS = 15
# Count part: constant 1, a number 0.4, yes/no 0.3. Extra zeros: constant -0.6, another number 0.5.
B, G = np.array([1, 0.4, 0.3]), np.array([-0.6, 0.5])
# Name, effects of the count part, of the extra zeros, standard deviations, correlation within a part.
CASES = [("Count: intercept and slope", 2, 0, [0.5, 0.3], 0.4), ("Zeros: intercept and slope", 0, 2, [1, 0.7], 0.4),
         ("Count: intercept and slope; zeros: intercept", 2, 1, [0.5, 0.3, 1], 0.4), ("Count: intercept; zeros: intercept and slope", 1, 2, [0.5, 1, 0.7], 0.4)]


def factor(l):
    """Lower triangular, from the parameters in the order of (44)."""
    return np.array([[np.exp(l[0])]]) if len(l) == 1 else np.array([[np.exp(l[0]), 0], [l[1], np.exp(l[2])]])


class Model:
    def __init__(self, y, X, Z, group, p, q):
        self.y, self.X, self.Z, self.start, self.p, self.q = y, X, Z, np.nonzero(np.diff(group, prepend=-1))[0], p, q
        self.np, self.nq = p * (p + 1) // 2, q * (q + 1) // 2
        self.group, self.d, self.groups = group, p + q, len(self.start)
        self.zero, self.const = y == 0, -gammaln(y + 1)

    def place(self, middle, K, step, reach):
        """Points middle + K u for each group, with u on an even grid inside a ball."""
        axis = np.arange(-np.ceil(reach / step), np.ceil(reach / step) + 1) * step
        U = np.stack(np.meshgrid(*[axis] * self.d, indexing="ij"), -1).reshape(-1, self.d)
        U = U[(U * U).sum(1) <= reach**2]
        self.V = middle[:, None] + np.einsum("jab,pb->jpa", K, U)
        self.w = (self.d * np.log(step / np.sqrt(2 * np.pi)) + np.linalg.slogdet(K)[1])[:, None] - (self.V**2).sum(2) / 2

    def settle(self, t, rounds=1, fine=False):
        for _ in range(rounds):
            P = self.value(t, True)
            mean = np.einsum("jp,jpa->ja", P, self.V)
            E = self.V - mean[:, None]
            cov = np.einsum("jp,jpa,jpb->jab", P, E, E) * 1.3 + 1e-4 * np.eye(self.d)
            self.place(mean, np.linalg.cholesky(cov), *((0.8, 5.6) if fine else (1.0, 5.0)))

    def value(self, t, only_weights=False):
        """log L and its gradient, (151) and (152)."""
        b, g, lc, lz = t[:3], t[3:5], t[5:5 + self.np], t[5 + self.np:]
        eta, zeta = (self.X @ b)[:, None], (self.Z @ g)[:, None]
        V1, V2 = self.V[self.group][:, :, :self.p], self.V[self.group][:, :, self.p:]
        if self.p:
            C = factor(lc)
            eta = eta + np.einsum("ia,ipa->ip", self.X[:, :self.p] @ C, V1)
        if self.q:
            D = factor(lz)
            zeta = zeta + np.einsum("ia,ipa->ip", self.Z[:, :self.q] @ D, V2)
        mu = exp(eta)
        z = self.zero
        l = self.y[:, None] * eta - mu + self.const[:, None] - softplus(zeta)
        l[z] = (np.logaddexp(zeta, -mu) - softplus(zeta))[z]
        A = np.add.reduceat(l, self.start) + self.w
        top = A.max(1, keepdims=True)
        P = np.exp(A - top)
        total = P.sum(1, keepdims=True)
        if only_weights:
            return P / total
        W = np.repeat(P / total, np.diff(np.append(self.start, len(self.y))), axis=0)
        r = np.where(z[:, None], 1 / (1 + exp(np.clip(-mu - zeta, -700, 700))), 0)
        one, two = W * (1 - r) * (self.y[:, None] - mu), W * (r - 1 / (1 + exp(-zeta)))
        grad = [self.X.T @ one.sum(1), self.Z.T @ two.sum(1)]
        for k, part, V, U, l in ((self.p, one, V1, self.X, lc), (self.q, two, V2, self.Z, lz)):
            if k:
                S = U[:, :k].T @ np.einsum("ip,ipa->ia", part, V)  # d log L / d Gamma
                grad.append([S[0, 0] * np.exp(l[0])] if k == 1 else [S[0, 0] * np.exp(l[0]), S[1, 0], S[1, 1] * np.exp(l[2])])
        return (top + np.log(total)).sum(), np.concatenate(grad)


def simulate(seed, case, groups):
    _, p, q, s, rho = case
    rng = np.random.default_rng(seed)
    group = np.repeat(np.arange(groups), ROWS)
    n = len(group)
    X = np.column_stack([np.ones(n), rng.normal(size=n), rng.random(n) < 0.5])
    Z = np.column_stack([np.ones(n), rng.normal(size=n)])
    v = rng.normal(size=(groups, p + q))
    effects = np.zeros((groups, p + q))
    for first, k in ((0, p), (p, q)):
        if k:
            effects[:, first] = s[first] * v[:, first]
        if k == 2:
            effects[:, first + 1] = s[first + 1] * (rho * v[:, first] + np.sqrt(1 - rho**2) * v[:, first + 1])
    eta = X @ B + (X[:, :p] * effects[group, :p]).sum(1)
    zeta = Z @ G + (Z[:, :q] * effects[group, p:]).sum(1)
    return rng.poisson(np.exp(eta)) * (rng.random(n) > 1 / (1 + np.exp(-zeta))), X, Z, group


def spread(l):
    """Standard deviations and correlation on the scales of their limits."""
    if len(l) == 1:
        return np.array(l)
    s = np.log(np.exp(l[2]) ** 2 + l[1] ** 2) / 2
    return np.array([l[0], s, np.arctanh(np.clip(l[1] / np.exp(s), -1 + 1e-12, 1 - 1e-12))])


def fit(job):
    seed, number, groups = job
    case = CASES[number]
    _, p, q, s, rho = case
    y, X, Z, group = simulate(seed, case, groups)
    model = Model(y, X, Z, group, p, q)
    best, ends = None, []
    for size in (0.5, 1.0):
        entries = [[np.log(size)], [np.log(size), 0.0, np.log(0.6 * size)]]
        start = np.concatenate([[np.log(y[y > 0].mean()), 0, 0, -1, 0]] + [entries[k - 1] for k in (p, q) if k])
        # A wide grid first, then grids that fit each group.
        model.place(np.zeros((groups, model.d)), np.repeat(np.eye(model.d)[None], groups, 0), 0.45, 4.5)
        model.settle(start, 3)
        last = -np.inf
        for _ in range(8):
            found = minimize(lambda t: tuple(-v / len(y) for v in model.value(t)), start, jac=True, method="BFGS", options={"gtol": 1e-6, "maxiter": 200})
            start = found.x
            model.settle(start, 2)
            now = model.value(start)[0]
            if abs(now - last) < 1e-3:
                break
            last = now
        ends.append(now)
        if best is None or now > best[0]:
            best = now, start, model.V, model.w
    # The last steps and the standard errors use a finer grid.
    _, t, model.V, model.w = best
    model.settle(t, 2, True)
    t = minimize(lambda t: tuple(-v / len(y) for v in model.value(t)), t, jac=True, method="BFGS", options={"gtol": 1e-7, "maxiter": 200}).x
    parts = lambda t: np.concatenate([t[:5]] + [spread(l) for l in (t[5:5 + model.np], t[5 + model.np:]) if len(l)])
    e = 1e-4 * np.eye(len(t))
    H = np.array([(model.value(t + d)[1] - model.value(t - d)[1]) / 2e-4 for d in e])
    J = np.array([(parts(t + d) - parts(t - d)) / 2e-4 for d in e]).T
    truth = np.concatenate([B, G] + [np.array([np.log(s[f])] if k == 1 else [np.log(s[f]), np.log(s[f + 1]), np.arctanh(rho)]) for f, k in ((0, p), (p, q)) if k])
    at = parts(t)
    # On the boundary: a standard deviation of 0, or a correlation of 1 or -1.
    edge = any(np.exp(l[0]) < 0.02 or len(l) == 3 and (np.exp(spread(l)[1]) < 0.02 or np.exp(l[2]) < 0.02) for l in (t[5:5 + model.np], t[5 + model.np:]) if len(l))
    try:
        se = np.sqrt(np.diag(J @ np.linalg.inv(-(H + H.T) / 2) @ J.T))
    except np.linalg.LinAlgError:
        se = np.full(len(at), np.nan)
    return edge, abs(ends[0] - ends[1]) > 1e-2, at, truth, se, model.value(t)[0]


if __name__ == "__main__":
    sets = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    chosen = [int(a) - 1 for a in sys.argv[2:]] or range(len(CASES))
    with Pool(4) as pool:
        for number in chosen:
            for groups in (20, 50, 100):
                out = pool.map(fit, [(1000 * number + r, number, groups) for r in range(sets)], chunksize=1)
                good = [o for o in out if not o[0] and np.isfinite(o[4]).all()]
                at, se, truth = np.array([o[2] for o in good]), np.array([o[4] for o in good]), out[0][3]
                covered = 100 * (np.abs(at - truth) < 1.959964 * se).mean(0)
                p, q = CASES[number][1:3]
                kinds = [k for part in (p, q) if part for k in (["sd"] if part == 1 else ["sd", "sd", "cor"])]
                shown = [f"{(np.exp(at[:, 5 + i]) if k == 'sd' else np.tanh(at[:, 5 + i])).mean():.2f}; {covered[5 + i]:.0f}%" for i, k in enumerate(kinds)]
                print(f"| {CASES[number][0]} | {groups} | {len(good)} of {sets} | {covered[:5].min():.0f}% to {covered[:5].max():.0f}% | {' | '.join(shown)} |"
                      f"   edge {sum(o[0] for o in out)}, several peaks {sum(o[1] for o in out)}", flush=True)
