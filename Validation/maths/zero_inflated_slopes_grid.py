"""The integration rule of section 15 of Docs/Maths.md, tried on random groups. Needs NumPy.

Zero-inflated Poisson and negative binomial with up to three random effects, intercepts and slopes, in the two parts.
log L_j is computed (a) by the first grid of the rule, (b) by the rule, and (c) by a separate finer grid that is moved
sideways and covers a wider range. The table shows the largest differences from (c).
    python3 zero_inflated_slopes_grid.py [groups for each line] [largest standard deviation]
"""
import sys
from itertools import product
from multiprocessing import Pool

import numpy as np

from zero_inflated_grid import DROP, exp, softplus

# Random effects of the count part and of the extra-zero part; the first of each is the intercept.
CASES = {"Slope of the count": (2, 0), "Slope of the extra zeros": (0, 2), "Slope of the count, intercept of the zeros": (2, 1),
         "Intercept of the count, slope of the zeros": (1, 2), "Three effects of the count": (3, 0)}


class Group:
    """A, C: rows by random effects, so that eta = e + A v and zeta = g + C v with standard normal v."""

    shifts = (0.5, 0.5, 0.5)  # of the second grid

    def __init__(self, y, e, g, A, C, alpha):
        self.zero, self.y, self.e, self.g, self.A, self.C, self.alpha = y == 0, y, e, g, A, C, alpha
        self.d = A.shape[1]
        self.L = np.eye(self.d)  # v = L w
        self.scale = 0.0
        k = [np.arange(v) for v in y]
        self.const = np.array([np.log1p(alpha * v).sum() - np.log(v + 1).sum() for v in k])

    def rows(self, V):
        """For points V: eta and zeta, points by rows."""
        return self.e + V @ self.A.T, self.g + V @ self.C.T

    def count(self, eta, y, const):
        if self.alpha == 0:
            return const + y * eta - exp(eta)
        return const + y * eta - (y + 1 / self.alpha) * softplus(eta + np.log(self.alpha))

    def G(self, W):
        """In the coordinates w."""
        out = np.empty(len(W))
        z = self.zero
        for i in range(0, len(W), 4000):
            V = W[i:i + 4000] @ self.L.T
            eta, zeta = self.rows(V)
            c = self.count(eta, self.y, self.const)
            out[i:i + 4000] = np.logaddexp(zeta[:, z], c[:, z]).sum(1) + c[:, ~z].sum(1) - softplus(zeta).sum(1) - (V * V).sum(1) / 2
        return out

    def parts(self, V):
        """Sizes of the second derivatives in the two indices, points by rows."""
        eta, zeta = self.rows(V)
        A, z, y = self.alpha, self.zero, self.y
        mu, p = exp(eta), 1 / (1 + exp(-zeta))
        c1, c2 = (y - mu) / (1 + A * mu), -mu * (1 + A * y) / (1 + A * mu) ** 2
        r = np.where(z, 1 / (1 + exp(np.clip(self.count(eta, y, self.const) - zeta, -700, 700))), 0)
        q = 1 - r
        return np.abs(q * c2 + r * q * c1 * c1), np.abs(r * q - p * (1 - p)), c1, p

    def curvature(self, W):
        """N of each direction of w: that of the normal density, and the sizes of the second derivatives of the rows."""
        V, a, c = W @ self.L.T, (self.A @ self.L) ** 2, (self.C @ self.L) ** 2
        one, two, _, _ = self.parts(V)
        return (self.L**2).sum(0) + one @ a + two @ c

    def turn(self, w):
        """New coordinates in which the integrand is about as wide in every direction near w."""
        v = self.L @ w
        one, two, _, _ = self.parts(v[None])
        N = np.eye(self.d) + self.A.T * one[0] @ self.A + self.C.T * two[0] @ self.C
        self.L = np.linalg.inv(np.linalg.cholesky(N)).T
        return np.linalg.solve(self.L, v)

    def bound(self, M, H):
        """(171): an upper limit of G in the boxes with centres M and half sides H."""
        out = np.empty(len(M))
        a, c, z = self.A @ self.L, self.C @ self.L, self.zero
        for i in range(0, len(M), 2000):
            m, h = M[i:i + 2000], H[i:i + 2000]
            eta, zeta = self.e + m @ a.T, self.g + m @ c.T
            low, high = eta - h @ np.abs(a).T, zeta + h @ np.abs(c).T
            f = self.count(low[:, z], self.y[z], self.const[z])
            top = (np.logaddexp(high[:, z], f) - softplus(high[:, z])).sum(1)
            # The counts above zero and the normal density are concave: below the tangent plane in the centre.
            v = m @ self.L.T
            _, _, c1, p = self.parts(v)
            slope = c1[:, ~z] @ a[~z] - p[:, ~z] @ c[~z] - v @ self.L
            top += self.count(eta[:, ~z], self.y[~z], self.const[~z]).sum(1) - softplus(zeta[:, ~z]).sum(1) - (v * v).sum(1) / 2
            out[i:i + 2000] = top + (np.abs(slope) * h).sum(1)
        return np.where(np.isnan(out), np.inf, out)


def climb(group, w):
    """A step along the slope with the sizes of the curvatures never overshoots much; good enough to find some peak."""
    for _ in range(60):
        e = 1e-5 * np.eye(group.d)
        slope = (group.G(w + e) - group.G(w - e)) / 2e-5
        N = group.curvature(w[None])[0] * group.d
        step, here = slope / N, group.G(w[None])[0]
        while group.G((w + step)[None])[0] < here and np.abs(step).max() > 1e-9:
            step /= 2
        w = w + step
        if np.abs(step).max() < 1e-3:
            break
    return w


def covered(group):
    d = group.d
    ceiling = group.const[~group.zero] + 0.0
    y = group.y[~group.zero]
    ceiling = group.count(np.log(np.maximum(y, 1)), y, ceiling).sum()
    w = group.turn(climb(group, np.zeros(d)))
    best = group.G(w[None])[0]
    # |v| <= R outside of which G is far below; in w a box that contains this ball.
    R = np.sqrt(2 * max(0, ceiling - best + DROP)) + 1e-9
    half = R * np.sqrt((np.linalg.inv(group.L) ** 2).sum(1))
    M, H = np.zeros((1, d)), half[None].copy()
    done, seen = [], 0
    while len(M):
        seen += len(M)
        if seen > 400_000:
            return None, None, best, seen
        best = max(best, group.G(M).max())
        keep = group.bound(M, H) >= best - DROP
        M, H = M[keep], H[keep]
        N = np.sqrt(group.curvature(M))
        ratio = H * N
        small = ratio.max(1) <= 1  # sides of at most 2/sqrt(N)
        done.append((M[small], H[small]))
        M, H, k = M[~small], H[~small], ratio[~small].argmax(1)
        rows = np.arange(len(M))
        H = H.copy()
        H[rows, k] /= 2
        shift = np.zeros_like(M)
        shift[rows, k] = H[rows, k]
        M, H = np.concatenate([M - shift, M + shift]), np.concatenate([H, H])
    M, H = (np.concatenate(x) for x in zip(*done))
    keep = group.bound(M, H) >= best - DROP
    return M[keep], H[keep], best, seen


def points(M, H, h, shift):
    out = []
    for lo, hi in zip(M - H, M + H):
        axes = [(np.arange(np.ceil(a / s - t), np.ceil(b / s - t)) + t) * s for a, b, s, t in zip(lo, hi, h, shift)]
        if all(len(a) for a in axes):
            out.append(np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, len(h)))
    return np.concatenate(out) if out else np.zeros((0, len(h)))


def total(G):
    return G.max() + np.log(np.exp(G - G.max()).sum()) if len(G) else -np.inf


def rule(group):
    M, H, best, seen = covered(group)
    if M is None:
        return np.nan, np.nan, 0, seen, None
    constant = np.log(np.linalg.det(group.L)) - 0.5 * group.d * np.log(2 * np.pi)
    size = np.maximum(np.sqrt(group.curvature(M)).max(0), np.maximum(np.abs(group.A @ group.L).max(0), np.abs(group.C @ group.L).max(0)))
    h, first, count = 0.9 / size, None, 0
    for _ in range(6):
        if np.prod(2 * H / h, axis=1).sum() > 4e6:
            return np.nan, np.nan if first is None else first + constant, count, seen, (M, H, h)
        A, B = points(M, H, h, (0, 0, 0)), points(M, H, h, group.shifts)
        a, b = total(group.G(A)) + np.log(h).sum(), total(group.G(B)) + np.log(h).sum()
        count += len(A) + len(B)
        first = a if first is None else first
        if abs(a - b) < 2e-8:
            return np.logaddexp(a, b) - np.log(2) + constant, first + constant, count, seen, (M, H, h)
        h = h / 2 ** (1 if group.d < 3 else 0.5)
    return np.nan, first + constant, count, seen, (M, H, h)


def reference(group, found):
    """An even grid over the box around everything found, with wider margins, other steps and other places."""
    M, H, h = found
    lo, hi = (M - H).min(0) - 1.5 * h, (M + H).max(0) + 1.5 * h
    h = h / (1.37 if group.d == 3 else 2.3)
    if np.prod((hi - lo) / h) > 3e6:
        return np.nan
    axes = [np.arange(a, b, s) + 0.37 * s for a, b, s in zip(lo, hi, h)]
    W = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, group.d)
    return total(group.G(W)) + np.log(h).sum() + np.log(np.linalg.det(group.L)) - 0.5 * group.d * np.log(2 * np.pi)


def factor(rng, k, largest):
    """The Cholesky factor of a covariance matrix with random standard deviations and correlations."""
    s = np.exp(rng.uniform(np.log(0.05), np.log(largest), k))
    B = np.linalg.cholesky(np.cov(rng.normal(size=(k, k + 4))) + 0.05 * np.eye(k)) if k > 1 else np.eye(k)
    return s[:, None] * B / np.sqrt((B * B).sum(1))[:, None]


def draw(rng, parts, largest, is_hard):
    p, q = parts
    n = int(rng.integers(20, 120)) if is_hard else int(np.exp(rng.uniform(0, np.log(100))))
    U = np.column_stack([np.ones(n), rng.normal(size=n), rng.random(n) < 0.5])[:, :max(p, 1)]
    W = np.column_stack([np.ones(n), rng.normal(size=n)])[:, :max(q, 1)]
    A, C = np.zeros((n, p + q)), np.zeros((n, p + q))
    if p:
        A[:, :p] = U @ factor(rng, p, largest)
    if q:
        C[:, p:] = W @ factor(rng, q, largest)
    alpha = 0.0 if rng.random() < 0.5 else float(np.exp(rng.uniform(np.log(0.05), np.log(3))))
    if is_hard:
        # Many zeros with a few large counts, which pull the group's random effects in opposite directions.
        k = int(rng.integers(1, 8))
        y = np.concatenate([np.zeros(n - k, int), rng.poisson(np.exp(rng.uniform(1, 3.5)), k) + 1])
        e, g = rng.uniform(-2, 2) + 0.3 * rng.normal(size=n), rng.uniform(-4, 1) + 0.3 * rng.normal(size=n)
    else:
        e, g = rng.uniform(-1.5, 3) + rng.normal(size=n) * rng.uniform(0, 1), rng.uniform(-5, 2) + rng.normal(size=n)
        v = rng.normal(size=p + q) * 1.2
        mu = np.exp(np.minimum(e + A @ v, 6))
        if alpha:
            mu = mu * rng.gamma(1 / alpha, alpha, n)
        y = rng.poisson(mu) * (rng.random(n) > 1 / (1 + np.exp(-(g + C @ v))))
    return Group(y, e, g, A, C, alpha)


def trial(job):
    seed, name, largest, is_hard = job
    group = draw(np.random.default_rng(seed), CASES[name], largest, is_hard)
    with np.errstate(all="ignore"):
        value, first, count, boxes, found = rule(group)
        ref = reference(group, found) if found else np.nan
    return abs(first - ref), abs(value - ref), count, boxes, ref, value


if __name__ == "__main__":
    many = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    largest = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
    with Pool(4) as pool:
        for is_hard, name in product((False, True), CASES):
            out = np.array(pool.map(trial, [(100 * i + len(name), name, largest, is_hard) for i in range(many)], chunksize=2))
            known = ~np.isnan(out[:, 4])
            print(f"{'hard' if is_hard else 'random':6s} {name:43s} {known.sum():4d} compared | first grid {np.nanmax(out[known, 0]):7.1e} | rule {np.nanmax(out[known, 1]):7.1e}"
                  f" | points {np.median(out[:, 2]):6.0f}, most {out[:, 2].max():8.0f} | boxes {np.median(out[:, 3]):6.0f}, most {out[:, 3].max():7.0f} | not settled {np.isnan(out[:, 5]).sum()}", flush=True)
