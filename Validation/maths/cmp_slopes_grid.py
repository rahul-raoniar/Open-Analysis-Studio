"""The integration rule of section 17 of Docs/Maths.md, tried on random groups. Needs NumPy.

Conway-Maxwell-Poisson counts, given their mean, with a random intercept and one or two random slopes. log L_j is computed (a) by the
first grid of the rule, (b) by the rule, and (c) by a separate finer grid that is moved sideways and covers a wider range.
    python3 cmp_slopes_grid.py [groups for each line] [largest standard deviation]
"""
import sys
from multiprocessing import Pool

import numpy as np

from cmp_grid import CMP, LOGF
from zero_inflated_slopes_grid import Group as Base, factor, reference, rule

LOW, HIGH, STEP = -20.0, 7.0, 0.005
EDGES = np.arange(LOW, HIGH + STEP / 2, STEP)


class Group(Base):
    """One index, eta = e + A v. log lambda and log Z come from tables with their slopes (cubic Hermite), one for each of `nus`."""

    # The second grid moves by a different part of a step in each direction. An error that runs diagonally shows up in no other way.
    shifts = (0.5, 0.25, 0.125)

    def __init__(self, y, e, A, nus, kind):
        self.y, self.e, self.A, self.nu, self.kind, self.d = y, e, A, nus[kind], kind, A.shape[1]
        self.zero, self.const, self.C, self.L = y == 0, -self.nu * LOGF[y], np.zeros_like(A), np.eye(A.shape[1])
        parts = [[CMP(np.exp(EDGES[i:i + 100]), nu) for i in range(0, len(EDGES), 100)] for nu in nus]
        self.t, self.Z, V = [np.array([np.concatenate([getattr(c, name) for c in own]) for own in parts]) for name in ("t", "logZ", "V")]
        mu = np.exp(EDGES)
        self.dt = mu / np.maximum(V, 1e-300)
        self.dZ = mu * self.dt

    def table(self, eta):
        x = (np.clip(eta, LOW, HIGH - 1e-9) - LOW) / STEP
        k = x.astype(int)
        s = x - k
        a, b, c, d = (1 + 2 * s) * (1 - s) ** 2, s * (1 - s) ** 2 * STEP, s * s * (3 - 2 * s), s * s * (s - 1) * STEP
        kind = self.kind if k.shape[-1] == len(self.kind) else self.kind[~self.zero]  # the search asks for the rows above zero alone
        i = np.broadcast_to(kind, k.shape)
        return [a * f[i, k] + b * g[i, k] + c * f[i, k + 1] + d * g[i, k + 1] for f, g in ((self.t, self.dt), (self.Z, self.dZ))]

    def count(self, eta, y, const):
        t, Z = self.table(eta)
        return const + y * t - Z

    def G(self, W):
        out = np.empty(len(W))
        for i in range(0, len(W), 4000):
            V = W[i:i + 4000] @ self.L.T
            out[i:i + 4000] = self.count(self.e + V @ self.A.T, self.y, self.const).sum(1) - (V * V).sum(1) / 2
        return out

    def curvature(self, W):
        """(165): nu mu for each row, without the narrow peaks of the second derivative."""
        mu = np.exp(np.minimum(self.e + W @ self.L.T @ self.A.T, HIGH))
        return (self.L**2).sum(0) + (self.nu * mu) @ (self.A @ self.L) ** 2

    def turn(self, w):
        v = self.L @ w
        mu = np.exp(np.minimum(self.e + self.A @ v, HIGH))
        self.L = np.linalg.inv(np.linalg.cholesky(np.eye(self.d) + self.A.T * (self.nu * mu) @ self.A)).T
        return np.linalg.solve(self.L, v)

    def bound(self, M, H):
        """Each row at the best index inside the box, and the normal density below its tangent plane."""
        out, a = np.empty(len(M)), self.A @ self.L
        with np.errstate(divide="ignore"):
            peak = np.log(self.y)
        for i in range(0, len(M), 2000):
            m, h = M[i:i + 2000], H[i:i + 2000]
            eta, side, v = self.e + m @ a.T, h @ np.abs(a).T, m @ self.L.T
            out[i:i + 2000] = (self.count(np.clip(peak, eta - side, eta + side), self.y, self.const).sum(1)
                               - (v * v).sum(1) / 2 + (np.abs(v @ self.L) * h).sum(1))
        return out


def draw(rng, d, largest, nus, is_hard):
    n = int(rng.integers(20, 80)) if is_hard else int(np.exp(rng.uniform(0, np.log(60))))
    nu, kind = np.exp(rng.uniform(*np.log(nus), size=3)), rng.integers(0, 3, n)
    U = np.column_stack([np.ones(n), rng.normal(size=n), rng.random(n) < 0.5])[:, :d]
    A = U @ factor(rng, d, largest)
    e = rng.uniform(-2, 2.5) + rng.normal(size=n) * rng.uniform(0, 0.6)
    group = Group(np.zeros(n, int), e, A, nu, kind)
    t, Z = group.table(np.minimum(e + A @ rng.normal(size=d) * 1.2, 5))
    k = np.arange(3000)
    p = np.exp(t[:, None] * k - group.nu[:, None] * LOGF[:3000] - Z[:, None])
    y = np.array([min(np.searchsorted(np.cumsum(q) / q.sum(), rng.random()), 2999) for q in p])
    if is_hard:  # counts that fit neither the model nor each other
        y = np.where(rng.random(n) < 0.3, rng.integers(0, 40, n), np.where(rng.random(n) < 0.5, 0, y))
    group.y, group.zero, group.const = y, y == 0, -group.nu * LOGF[y]
    return group


def trial(job):
    seed, d, largest, nus = job
    group = draw(np.random.default_rng(seed), d, largest, nus, seed % 2 == 1)
    value, first, count, seen, found = rule(group)
    ref = np.nan if np.isnan(value) else reference(group, found)
    return abs(first - ref), abs(value - ref), count, seen, np.isnan(value), np.isnan(ref) and not np.isnan(value)


if __name__ == "__main__":
    many = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    largest = float(sys.argv[2]) if len(sys.argv) > 2 else 1.5
    with Pool(4) as pool:
        for d in (2, 3):
            for name, nus in (("nu 0.1 to 1", (0.1, 1)), ("nu 1 to 5", (1, 5)), ("nu 5 to 10", (5, 10))):
                o = np.array(pool.map(trial, [(i, d, largest, nus) for i in range(many)], chunksize=1), float)
                print(f"{d} effects, {name:12s} {many} groups | first grid {np.nanmax(o[:, 0]):.1e} | rule {np.nanmax(o[:, 1]):.1e} | points {np.median(o[:, 2]):.0f}, most {o[:, 2].max():.0f}"
                      f" | boxes {np.median(o[:, 3]):.0f}, most {o[:, 3].max():.0f} | not settled {int(o[:, 4].sum())} | without a reference {int(o[:, 5].sum())}", flush=True)
