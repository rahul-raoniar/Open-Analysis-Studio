"""The integration rule of section 13 of Docs/Maths.md, tried on random groups. Needs NumPy.

Zero-inflated Poisson and negative binomial with random intercepts in the count part, the extra-zero part or both.
log L_j is computed (a) by the rule of section 1, which looks for one peak and walks outwards, (b) by the rule of
section 13, and (c) by a separate finer grid that is moved sideways. The table shows the largest differences from (c).
    python3 zero_inflated_grid.py [groups for each line] [largest standard deviation]
"""
import sys
from multiprocessing import Pool

import numpy as np

DROP = 40.0
CASES = {"Count part": (True, False), "Extra-zero part": (False, True), "Both parts": (True, True)}


def exp(x):
    return np.exp(np.minimum(x, 300))  # far outside, where only its size matters


def softplus(x):
    return np.logaddexp(0, x)


class Group:
    """e, g: the fixed parts of the two indices; s: the two standard deviations; alpha = 0 is Poisson."""

    def __init__(self, y, e, g, s, alpha):
        self.zero = y == 0
        self.y, self.ep, self.gp = y[~self.zero], e[~self.zero], g[~self.zero]
        self.e0, self.g0, self.s, self.alpha = e[self.zero], g[self.zero], s, alpha
        self.d = [k for k in (0, 1) if s[k] > 0]
        k = [np.arange(v) for v in self.y]
        lgamma = np.array([np.log(np.arange(1, v + 1)).sum() for v in self.y])
        self.const = np.array([np.log1p(alpha * v).sum() for v in k]) - lgamma if len(self.y) else np.zeros(0)

    def log_f0(self, eta):
        return -exp(eta) if self.alpha == 0 else -softplus(eta + np.log(self.alpha)) / self.alpha

    def count(self, eta):
        if self.alpha == 0:
            return self.const + self.y * eta - exp(eta)
        return self.const + self.y * eta - (self.y + 1 / self.alpha) * softplus(eta + np.log(self.alpha))

    def slope(self, eta):
        mu = exp(eta)
        return (self.y - mu) / (1 + self.alpha * mu)

    # The pieces of G for arrays a (v of the count part) and b (v of the extra-zero part).
    def zeros(self, a, b):
        e, g = self.e0 + self.s[0] * a[:, None], self.g0 + self.s[1] * b[:, None]
        return (np.logaddexp(g, self.log_f0(e)) - softplus(g)).sum(1)

    def counts(self, a):
        return self.count(self.ep + self.s[0] * a[:, None]).sum(1)

    def others(self, b):
        return -softplus(self.gp + self.s[1] * b[:, None]).sum(1)

    def G(self, V):
        out = np.empty(len(V))
        for i in range(0, len(V), 4000):
            a, b = V[i:i + 4000].T
            out[i:i + 4000] = self.zeros(a, b) + self.counts(a) + self.others(b) - (a * a + b * b) / 2
        return out

    def curvature(self, V):
        """1 + sigma^2 times the sum of the sizes of the second derivatives in each index."""
        out = np.empty((len(V), 2))
        for i in range(0, len(V), 4000):
            a, b = V[i:i + 4000].T
            e, g = self.e0 + self.s[0] * a[:, None], self.g0 + self.s[1] * b[:, None]
            mu, A = exp(e), self.alpha
            r = 1 / (1 + exp(np.clip(self.log_f0(e) - g, -700, 700)))
            p = 1 / (1 + exp(-g))
            l1, l2 = -mu / (1 + A * mu), -mu / (1 + A * mu) ** 2
            one = np.abs((1 - r) * (l2 + r * l1 * l1)).sum(1)
            two = np.abs(r * (1 - r) - p * (1 - p)).sum(1)
            m, q = exp(self.ep + self.s[0] * a[:, None]), 1 / (1 + exp(-(self.gp + self.s[1] * b[:, None])))
            one += (m * (1 + A * self.y) / (1 + A * m) ** 2).sum(1)
            two += (q * (1 - q)).sum(1)
            out[i:i + 4000] = np.column_stack([1 + self.s[0] ** 2 * one, 1 + self.s[1] ** 2 * two])
        return out

    def bound(self, lo, hi):
        """An upper limit of G in each box: the zeros are monotone, the positive counts concave."""
        a, b, c, d = lo[:, 0], hi[:, 0], lo[:, 1], hi[:, 1]
        top = self.zeros(a, d) + self.others(c)
        fa, fb = self.counts(a) - a * a / 2, self.counts(b) - b * b / 2
        ga = self.s[0] * self.slope(self.ep + self.s[0] * a[:, None]).sum(1) - a
        gb = self.s[0] * self.slope(self.ep + self.s[0] * b[:, None]).sum(1) - b
        # The two tangents of a concave function cross above it.
        width = b - a
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(ga - gb > 0, (fb - fa - gb * width) / (ga - gb), 0)
        t = np.clip(t, 0, width)
        cross = np.where(np.abs(fa) < np.abs(fb), fa + ga * t, fb - gb * (width - t))  # from the end with less rounding
        top += np.where(ga <= 0, fa, np.where(gb >= 0, fb, cross))
        near = np.where((c <= 0) & (d >= 0), 0, np.minimum(np.abs(c), np.abs(d)))
        return np.where(np.isnan(top), np.inf, top - near**2 / 2)


def covered(group):
    """The boxes that can hold G within DROP of its largest value, and that value."""
    d = group.d
    lo, hi = np.zeros((1, 2)), np.zeros((1, 2))
    best = group.G(lo)[0]
    ceiling = group.count(np.log(np.maximum(group.y, 1))).sum() if len(group.y) else 0.0  # every row at its best
    R = np.sqrt(2 * (ceiling - best + DROP)) + 1e-9
    lo[:, d], hi[:, d] = -R, R
    target = np.array([min(1.0, 1 / group.s[k]) if group.s[k] > 0 else np.inf for k in (0, 1)])
    done = []
    while len(lo):
        best = max(best, group.G((lo + hi) / 2).max())
        keep = group.bound(lo, hi) >= best - DROP
        lo, hi = lo[keep], hi[keep]
        # No longer than 1, 1/sigma and twice the width a peak would have there.
        ratio = (hi - lo) * np.maximum(1 / target, np.sqrt(group.curvature((lo + hi) / 2)) / 2)
        k = ratio.argmax(1)
        small = ratio.max(1) <= 1
        done.append(np.stack([lo[small], hi[small]], 1))
        lo, hi, k = lo[~small], hi[~small], k[~small]
        mid = (lo + hi) / 2
        rows = np.arange(len(lo))
        h1, l2 = hi.copy(), lo.copy()
        h1[rows, k], l2[rows, k] = mid[rows, k], mid[rows, k]
        lo, hi = np.concatenate([lo, l2]), np.concatenate([h1, hi])
    done = np.concatenate(done)
    return done[group.bound(done[:, 0], done[:, 1]) >= best - DROP], best


def points(boxes, h, d, shift):
    """Grid points (k + shift) h that lie inside the boxes; half-open boxes, so none is taken twice."""
    out = []
    for lo, hi in boxes:
        axes = [np.array([0.0]), np.array([0.0])]
        for k in d:
            axes[k] = (np.arange(np.ceil(lo[k] / h[k] - shift), np.ceil(hi[k] / h[k] - shift)) + shift) * h[k]
        out.append(np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 2))
    return np.concatenate(out)


def total(G):
    return (G.max() + np.log(np.exp(G - G.max()).sum())) if len(G) else -np.inf


def rule(group):
    boxes, best = covered(group)
    d = group.d
    w = 1 / np.sqrt(group.curvature(boxes.mean(1)).max(0))
    h = np.array([0.9 * min(w[k], 1 / group.s[k]) if group.s[k] > 0 else 1.0 for k in (0, 1)])
    size = -0.5 * len(d) * np.log(2 * np.pi)
    old, count = total(group.G(points(boxes, h, d, 0))) + np.log(h[d]).sum(), 0
    first = None
    for _ in range(12):
        V = points(boxes, h, d, 0.5)
        count = 2 * len(V)
        new = np.logaddexp(old, total(group.G(V)) + np.log(h[d]).sum()) - np.log(2)
        first = old if first is None else first
        if abs(new - old) < 1e-8:
            return new + size, first + size, count, len(boxes)
        h = h / (2 if len(d) == 1 else 1)
        if len(d) == 2:
            h = h / 2
            old = total(group.G(points(boxes, h, d, 0))) + np.log(h[d]).sum()
        else:
            old = new
    return np.nan, first + size, count, len(boxes)


def one_peak(group):
    """Section 1: Newton from 0 to a peak, then outwards until G is 40 lower. Only for one random effect."""
    k = group.d[0]
    unit = np.eye(2)[k]
    f = lambda x: group.G(np.outer(np.atleast_1d(x), unit))
    x = 0.0
    for _ in range(200):
        e = 1e-5
        a, b, c = f([x - e, x, x + e])
        slope, bend = (c - a) / (2 * e), (a - 2 * b + c) / e**2
        step = slope / max(-bend, 1.0)
        while f(x + step)[0] < b - 1e-9 and abs(step) > 1e-9:
            step /= 2
        x += step
        if abs(step) < 1e-7:
            break
    h = min(1 / np.sqrt(max(1.0, group.curvature((x * unit)[None])[0, k])), 1 / group.s[k])
    old = None
    for _ in range(12):
        parts, top = [f(x)], f(x)[0]
        for sign in (1, -1):
            j = 1
            while True:
                g = f(x + sign * h * np.arange(j, j + 64))
                low = np.nonzero(g < max(top, g.max()) - DROP)[0]
                parts.append(g[:low[0]] if len(low) else g)
                top = max(top, g.max())
                if len(low):
                    break
                j += 64
        new = total(np.concatenate(parts)) + np.log(h) - 0.5 * np.log(2 * np.pi)
        if old is not None and abs(new - old) < 1e-8:
            return new
        old, h = new, h / 2
    return old


def reference(group):
    boxes, best = covered(group)
    lo, hi = boxes[:, 0].min(0) - 1, boxes[:, 1].max(0) + 1
    if len(group.d) == 1:  # the whole range that can matter, without the search for boxes
        hi[:] = np.sqrt(2 * (group.count(np.log(np.maximum(group.y, 1))).sum() - group.G(np.zeros((1, 2)))[0] + DROP)) + 1
        lo = -hi
    w = 1 / np.sqrt(group.curvature(boxes.mean(1)).max(0))
    h = np.array([min(w[k], 1 / group.s[k]) / (12 if len(group.d) == 1 else 3.7) if group.s[k] > 0 else 1.0 for k in (0, 1)])
    axes = [np.arange(lo[k], hi[k], h[k]) + 0.37 * h[k] if group.s[k] > 0 else np.array([0.0]) for k in (0, 1)]
    if len(axes[0]) * len(axes[1]) > 3_000_000:
        return np.nan
    V = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 2)
    return total(group.G(V)) + np.log(h[group.d]).sum() - 0.5 * len(group.d) * np.log(2 * np.pi)


def draw(rng, parts, largest):
    n = int(np.exp(rng.uniform(0, np.log(200))))
    s = [float(np.exp(rng.uniform(np.log(0.02), np.log(largest)))) if on else 0.0 for on in parts]
    alpha = 0.0 if rng.random() < 0.5 else float(np.exp(rng.uniform(np.log(0.05), np.log(5))))
    e = rng.uniform(-2, 4) + rng.normal(size=n) * rng.uniform(0, 1)
    g = rng.uniform(-6, 3) + rng.normal(size=n) * rng.uniform(0, 1.5)
    # The data come from a group far from, or near to, the average one.
    v = rng.normal(size=2) * 1.3
    mu = np.exp(np.minimum(e + s[0] * v[0], 7))
    if alpha:
        mu = mu * rng.gamma(1 / alpha, alpha, n)
    y = rng.poisson(mu) * (rng.random(n) > 1 / (1 + np.exp(-(g + s[1] * v[1]))))
    return Group(y, e, g, s, alpha)


def hard(rng, parts, largest):
    """Many zeros with a few large counts, which pull the group's random intercepts in opposite directions."""
    n, k = rng.integers(20, 300), rng.integers(1, 12)
    y = np.concatenate([np.zeros(n, int), rng.poisson(np.exp(rng.uniform(1, 4)), k) + 1])
    s = [float(rng.uniform(0.5, largest)) if on else 0.0 for on in parts]
    alpha = 0.0 if rng.random() < 0.5 else float(np.exp(rng.uniform(np.log(0.05), np.log(1))))
    e, g = rng.uniform(-2, 2) + 0.3 * rng.normal(size=n + k), rng.uniform(-4, 1) + 0.3 * rng.normal(size=n + k)
    return Group(y, e, g, s, alpha)


def peaks(group):
    k = group.d[0]
    boxes, best = covered(group)
    x = np.linspace(boxes[:, 0, k].min(), boxes[:, 1, k].max(), 4001)
    g = group.G(np.outer(x, np.eye(2)[k]))
    top = np.nonzero((g[1:-1] > g[:-2]) & (g[1:-1] >= g[2:]) & (g[1:-1] > best - 20))[0]
    return len(top)


def trial(job):
    seed, name, largest, make = job
    group = make(np.random.default_rng(seed), CASES[name], largest)
    with np.errstate(over="ignore"):
        ref = reference(group)
        value, first, count, boxes = rule(group)
        old, many = (one_peak(group), peaks(group)) if len(group.d) == 1 else (np.nan, 0)
    return abs(old - ref), abs(first - ref), abs(value - ref), count, many, ref


def show(name, out):
    known = ~np.isnan(out[:, 5])
    failed = np.isnan(out[known, 2]).sum()
    print(f"{name:23s} {known.sum():6d} groups | more than one peak {100 * (out[:, 4] > 1).mean():5.1f}% | one-peak rule: worst {np.nanmax(out[:, 0], initial=0):8.1e},"
          f" over 1e-6 in {np.nansum(out[:, 0] > 1e-6):4.0f} | first grid {np.nanmax(out[:, 1]):8.1e} | rule {np.nanmax(out[:, 2]):8.1e}"
          f" | points {np.median(out[:, 3]):.0f}, 99%: {np.quantile(out[:, 3], 0.99):.0f}, most {out[:, 3].max():.0f} | not settled {failed}"
          f" | no reference {(~known).sum()}", flush=True)


if __name__ == "__main__":
    many = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    largest = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
    # Known example with two peaks a deep valley apart: many zeros and a few large counts.
    y = np.array([0] * 200 + [19] * 8)
    deep = Group(y, np.full(208, 0.0), np.full(208, np.log(0.1 / 0.9)), [2.0, 0.0], 0.0)
    print(f"Two far peaks: one-peak rule off by {abs(one_peak(deep) - reference(deep)):.1e}, rule of section 13 by {abs(rule(deep)[0] - reference(deep)):.1e}")
    with Pool(7) as pool:
        for label, make in (("random", draw), ("hard", hard)):
            for name in CASES:
                some = many if name != "Both parts" else max(1, many // 4)
                jobs = [(1000 * i + len(name), name, largest, make) for i in range(some)]
                show(f"{name}, {label}", np.array(pool.map(trial, jobs, chunksize=5)))
