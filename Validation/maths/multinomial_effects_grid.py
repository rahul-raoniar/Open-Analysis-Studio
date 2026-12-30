"""The integration rule of section 11 of Docs/Maths.md, tried on random groups. Needs NumPy.

Multinomial logit with random effects by group. log L_j is computed by the rule (131) and (51) and by a separate, finer grid
that is moved sideways. The table shows the largest difference and the number of points.
    python3 multinomial_effects_grid.py [groups for each line] [largest standard deviation]
"""
import itertools
import sys
from multiprocessing import Pool

import numpy as np

LIMIT = 500_000
# name: categories, pairs (variable, category); variable 0 is the constant.
CASES = {
    "C = 3, two intercepts": (3, [(0, 1), (0, 2)]),
    "C = 3, intercept and slope of one category": (3, [(0, 1), (1, 1)]),
    "C = 4, three intercepts": (4, [(0, 1), (0, 2), (0, 3)]),
    "C = 3, two intercepts and a slope": (3, [(0, 1), (0, 2), (1, 1)]),
    "C = 5, four intercepts": (5, [(0, 1), (0, 2), (0, 3), (0, 4)]),
    "C = 3, two intercepts and two slopes": (3, [(0, 1), (1, 1), (0, 2), (1, 2)]),
}


class Group:
    """eta: fixed part of each index, n by C with 0 for the base; A: Z Gamma, n by C by d; y: the categories."""

    def __init__(self, eta, A, y):
        self.eta, self.A, self.y, self.d = eta, A, y, A.shape[2]
        v = np.zeros(self.d)
        for _ in range(200):
            g, slope, N = self.around(v)
            step = np.linalg.solve(N, slope)
            size = 1.0
            while self.G((v + size * step)[None])[0] < g - 1e-12 * abs(g) and size > 1e-10:
                size /= 2
            v = v + size * step
            if np.abs(step).max() < 1e-10:
                break
        self.mode, self.N = v, self.around(v)[2]
        self.K = np.linalg.cholesky(np.linalg.inv(self.N))

    def around(self, v):
        e = self.eta + self.A @ v
        p = np.exp(e - e.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        mean = np.einsum("nc,ncd->nd", p, self.A)
        own = self.A[np.arange(len(self.y)), self.y]
        N = np.eye(self.d) + np.einsum("nc,ncd,nce->de", p, self.A, self.A) - mean.T @ mean
        return self.G(v[None])[0], -v + (own - mean).sum(0), N

    def G(self, V):
        out = -0.5 * (V**2).sum(1) - 0.5 * self.d * np.log(2 * np.pi)
        for part in range(0, len(V), 4000):
            w = V[part:part + 4000]
            e = self.eta[None] + np.einsum("ncd,rd->rnc", self.A, w)
            top = e.max(2)
            out[part:part + 4000] += (e[:, np.arange(len(self.y)), self.y] - top - np.log(np.exp(e - top[..., None]).sum(2))).sum(1)
        return out

    def width(self, pairs):
        """The largest |K'(a_c - a_m)| over the rows, for all pairs of categories or only for those with the base."""
        chosen = itertools.combinations(range(self.A.shape[1]), 2) if pairs else [(0, c) for c in range(1, self.A.shape[1])]
        return max(np.linalg.norm((self.A[:, c] - self.A[:, m]) @ self.K, axis=1).max() for c, m in chosen)

    def grid(self, h, moved):
        """The sum over one grid, walked outwards from the mode, and the number of points."""
        top = self.G(self.mode[None])[0]
        near = np.array(list(itertools.product((-1, 0, 1), repeat=self.d)))
        seen, edge, total, points = set(), np.zeros((1, self.d), int), 0.0, 0
        code = (4001 ** np.arange(self.d)).astype(np.int64)
        seen.add(int((edge[0] + 2000) @ code))
        while len(edge):
            g = self.G(self.mode + h * (edge + moved) @ self.K.T)
            points += len(edge)
            if points > LIMIT:
                return None, points
            total += np.exp(g - top).sum()
            edge = edge[g > top - 30]
            nearby = np.unique((edge[:, None] + near[None]).reshape(-1, self.d), axis=0)
            fresh = [i for i, k in enumerate(((nearby + 2000) @ code).tolist()) if k not in seen and not seen.add(k)]
            edge = nearby[fresh]
        return top + np.log(total) + self.d * np.log(h) + np.log(np.diag(self.K)).sum(), points

    def rule(self, pairs=True, tolerance=1e-8):
        """Eq. 131 and 51. Returns the first grid, the first grid with its centres, the final value and its points."""
        h, points, first = 0.9 * min(1, 1 / self.width(pairs)), 0, None
        while True:
            one, a = self.grid(h, 0.0)
            two, b = self.grid(h, 0.5) if one is not None else (None, 0)
            points = a + b
            if two is None or points > LIMIT:
                return first, None, points, h
            both = np.logaddexp(one, two) - np.log(2)
            first = first or (one, both)
            if abs(both - one) < tolerance:
                return first, both, points, h
            h /= 2


def single(many, largest):
    """One random effect: the rule of section 1 with the step min(w, 1 / max |a_c - a_m|), halved until 1e-8."""
    worst, most = 0, 0
    for seed in range(many):
        rng = np.random.default_rng(seed)
        g = Group(*group(rng, 3, [[(0, 1)], [(1, 2)]][seed % 2], largest))
        h = min(1, 1 / g.width(True))
        before, _ = g.grid(h, 0.0)
        while True:
            h /= 2
            value, points = g.grid(h, 0.0)
            if abs(value - before) < 1e-8:
                break
            before = value
        worst, most = max(worst, abs(value - g.grid(h / 3, 0.21)[0])), max(most, points)
    print(f"one random effect, {many} groups, standard deviations 0.02 to {largest:g}: largest error {worst:.1e}, most points {most}")


def group(rng, C, pairs, largest):
    n = int(np.exp(rng.uniform(0, np.log(200))))
    d = len(pairs)
    scale = np.exp(rng.uniform(np.log(0.2), np.log(5)))
    X = np.column_stack([np.ones(n), rng.normal(size=n)]) * np.array([1, scale])
    root = np.tril(rng.normal(size=(d, d)))
    root /= np.linalg.norm(root, axis=1, keepdims=True)
    root *= np.exp(rng.uniform(np.log(0.02), np.log(largest), d))[:, None]
    A = np.zeros((n, C, d))
    for k, (variable, c) in enumerate(pairs):
        A[:, c] += X[:, [variable]] / (scale if variable else 1) * root[k]
    eta = np.column_stack([np.zeros(n), rng.normal(size=(1, C - 1)) + X[:, [1]] / scale * rng.normal(size=(1, C - 1))])
    e = eta + A @ rng.normal(size=d)
    return eta, A, (e + rng.gumbel(size=e.shape)).argmax(1)


def one(job):
    name, seed, largest = job
    C, pairs = CASES[name]
    g = Group(*group(np.random.default_rng(seed), C, pairs, largest))
    first, value, points, h = g.rule()
    if value is None:
        return name, None, None, None, points, None
    # The check: a grid with two thirds of the step, moved by an odd amount.
    fine = g.grid(h / 1.5, 0.21)[0]
    simple = g.rule(pairs=False)[0]
    return name, first[0], first[1], value, points, fine if fine is not None else np.nan, simple[1] if simple else np.nan


if __name__ == "__main__":
    many = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    largest = float(sys.argv[2]) if len(sys.argv) > 2 else 2
    if len(sys.argv) <= 3:
        single(many, largest)
    names = [n for n in CASES if len(CASES[n][1]) <= 3] if len(sys.argv) <= 3 else [n for n in CASES if len(CASES[n][1]) == 4]
    with Pool(6 if len(sys.argv) <= 3 else 3) as pool:
        results = pool.map(one, [(n, 1000 * i + 7, largest) for n in names for i in range(many)], chunksize=5)
    print(f"standard deviations 0.02 to {largest:g}, {many} groups of 1 to 200 rows for each line")
    print(f"{'':46}first grid   with centers   final      points: middle, largest   over the limit")
    for name in names:
        rows = [r for r in results if r[0] == name]
        done = [r for r in rows if r[3] is not None and np.isfinite(r[5])]
        off = lambda k: max(abs(r[k] - r[5]) for r in done)
        points = [r[4] for r in done]
        print(f"{name:46}{off(1):.1e}      {off(2):.1e}        {off(3):.1e}    {int(np.median(points)):8,} {max(points):10,}        {len(rows) - len(done)}"
              f"    pairs with the base only: {max(abs(r[6] - r[5]) for r in done if np.isfinite(r[6])):.1e}")
