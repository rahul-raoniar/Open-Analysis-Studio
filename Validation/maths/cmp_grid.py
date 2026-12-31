"""The integration rule of section 14 of Docs/Maths.md, tried on random groups. Needs NumPy.

Conway-Maxwell-Poisson counts, given their mean, with a random intercept in the mean. log L_j is computed (a) by the rule of
section 1, which looks for one peak and walks outwards, (b) by the rule of section 14, and (c) by a separate finer grid that covers
the whole range that can matter. The table shows the largest differences from (c).
    python3 cmp_grid.py [groups for each line] [largest standard deviation] [lines, as 0,1,2,3]
"""
import sys
from multiprocessing import Pool

import numpy as np

DROP = 40.0
LOGF = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, 40001)))])


class CMP:
    """log lambda, log Z, the variance and the third moment for means mu (an array) and one nu."""

    def __init__(self, mu, nu):
        mu = np.asarray(mu, float)
        top = mu.max()
        # Terms are needed until they are negligible: the spread is about sqrt(mu / nu), or mu itself near nu = 0.
        size = int(min(40000, top + 12 * np.sqrt(top / nu + 1) + 40 / min(nu, 1) ** 0.7 + 40))
        while True:
            y = np.arange(size)
            t = np.where(nu < 1, np.log(mu) - (1 - nu) * np.log1p(mu), nu * np.log(np.maximum(mu + (nu - 1) / (2 * nu), 1e-3 * mu)))
            if nu > 1:
                t = np.where(mu < 1, np.minimum(t, np.log(mu) + 1), t)
            low, high = np.full(mu.shape, -np.inf), np.full(mu.shape, np.inf)
            for _ in range(200):
                a = t[:, None] * y - nu * LOGF[:size]
                m = a.max(1, keepdims=True)
                p = np.exp(a - m)
                Z = p.sum(1)
                p /= Z[:, None]
                mean = p @ y
                d = y - mean[:, None]
                V = (p * d * d).sum(1)
                err = np.log(mean / mu)
                high, low = np.where(err > 0, t, high), np.where(err > 0, low, t)
                with np.errstate(over="ignore", divide="ignore", invalid="ignore"):  # V can vanish; the bracket then takes over
                    new = t - np.clip(np.nan_to_num(err * mean / V), -3, 3)
                out = (new <= low) | (new >= high)
                mid = np.where(np.isfinite(low) & np.isfinite(high), (low + high) / 2, np.where(np.isfinite(low), t + 0.5, t - 0.5))
                new = np.where(out, mid, new)
                if (np.abs(err) < 1e-13).all() or (np.abs(new - t) <= 1e-15 * np.maximum(1, np.abs(t))).all():
                    break
                t = np.where(np.abs(err) < 1e-13, t, new)
            if p[:, -1].max() < 1e-18 or size == 40000:
                break
            size = min(40000, 2 * size)
        self.t, self.logZ, self.V, self.k3 = t, m[:, 0] + np.log(Z), V, (p * d**3).sum(1)
        self.lost = p[:, -1].max() > 1e-14


class Group:
    def __init__(self, y, eta, s, nu):
        self.eta, self.back = np.unique(eta, return_inverse=True)  # rows with the same index are computed once
        self.y, self.s, self.nu = y, s, nu
        self.sums = np.bincount(self.back, y)
        self.many = np.bincount(self.back)
        self.fact = nu * LOGF[y].sum()
        self.lost = False

    def parts(self, v):
        e = self.eta + self.s * np.atleast_1d(v)[:, None]
        c = CMP(np.exp(e.ravel()), self.nu)
        self.lost |= c.lost
        return e, c

    def G(self, v):
        v = np.atleast_1d(np.asarray(v, float))
        out = np.empty(len(v))
        for i in range(0, len(v), 64):
            e, c = self.parts(v[i:i + 64])
            out[i:i + 64] = (self.sums * c.t.reshape(e.shape) - self.many * c.logZ.reshape(e.shape)).sum(1) - self.fact - v[i:i + 64] ** 2 / 2
        return out

    def curvature(self, v):
        """1 + sigma^2 times the sum of nu mu, eq. (165): the size of the second derivatives, without their narrow peaks."""
        e = self.eta + self.s * np.atleast_1d(v)[:, None]
        return 1 + self.s**2 * self.nu * (self.many * np.exp(e)).sum(1)

    def reach(self):
        """Every row is largest at eta = log y, so the sum of the rows is at most this."""
        best = 0.0
        for k in np.unique(self.y):
            n = (self.y == k).sum()
            if k > 0:
                c = CMP(np.array([float(k)]), self.nu)
                best += n * (k * c.t[0] - c.logZ[0] - self.nu * LOGF[k])
        return best

    def bound(self, a, b):
        """Eq. (166): each row at the point of [a, b] nearest to its own peak."""
        top = np.zeros(len(a))
        with np.errstate(divide="ignore"):
            peak = (np.log(self.y) - self.eta[self.back]) / self.s
        for k, p, e in {(int(y), float(q), float(z)) for y, q, z in zip(self.y, peak, self.eta[self.back])}:
            n = ((self.y == k) & (self.eta[self.back] == e)).sum()
            x = np.clip(p, a, b)
            c = CMP(np.exp(e + self.s * x), self.nu)
            top += n * (k * c.t - c.logZ - self.nu * LOGF[k])
        near = np.where((a <= 0) & (b >= 0), 0, np.minimum(np.abs(a), np.abs(b)))
        return top - near**2 / 2


def total(g):
    return g.max() + np.log(np.exp(g - g.max()).sum()) if len(g) else -np.inf


def covered(group):
    best = group.G(0.0)[0]
    R = np.sqrt(max(0, 2 * (group.reach() - best + DROP))) + 1e-9
    # The counts here come from means of at most 150. Beyond these means every row is far below its peak.
    cap = max(1.0, (np.log(3000 if group.nu < 1 else 800) - group.eta.max()) / group.s)
    a, b = np.array([-R]), np.array([min(R, cap)])
    done = []
    while len(a):
        best = max(best, group.G((a + b) / 2).max())
        keep = group.bound(a, b) >= best - DROP
        a, b = a[keep], b[keep]
        if not len(a):
            break
        small = (b - a) * max(1, group.s) <= 1
        done += list(zip(a[small], b[small]))
        a, b = a[~small], b[~small]
        mid = (a + b) / 2
        a, b = np.concatenate([a, mid]), np.concatenate([mid, b])
    done = np.array(sorted(done))
    return done, best, R


def start(group, boxes, best):
    """The first step, from the boxes whose middle matters."""
    mid = boxes.mean(1)
    mid = mid[group.G(mid) >= best - DROP]
    return 0.9 * min(1 / group.s, 1 / np.sqrt(group.curvature(mid).max() if len(mid) else 1))


def rule(group):
    boxes, best, _ = covered(group)
    h = start(group, boxes, best)
    grid = lambda h, shift: np.concatenate([(np.arange(np.ceil(a / h - shift), np.ceil(b / h - shift)) + shift) * h for a, b in boxes])
    old = total(group.G(grid(h, 0))) + np.log(h)
    first, many = old, len(grid(h, 0))
    while many < 20000:
        v = grid(h, 0.5)
        many += len(v)
        new = np.logaddexp(old, total(group.G(v)) + np.log(h)) - np.log(2)
        if abs(new - old) < 1e-8:
            return new - 0.5 * np.log(2 * np.pi), first - 0.5 * np.log(2 * np.pi), many
        old, h = new, h / 2
    return np.nan, first - 0.5 * np.log(2 * np.pi), many


def one_peak(group):
    x = 0.0
    for _ in range(100):
        e = 1e-4
        a, b, c = group.G([x - e, x, x + e])
        step = (c - a) / (2 * e) / max(-(a - 2 * b + c) / e**2, 1.0)
        step = float(np.clip(step, -1, 1))  # near the kinks the slope is almost infinite
        while abs(step) > 1e-9 and group.G(x + step)[0] < b - 1e-9:
            step /= 2
        x += step
        if abs(step) < 1e-6:
            break
    h, old = min(1 / np.sqrt(group.curvature(x)[0]), 1 / group.s), None
    for _ in range(12):
        parts, top = [group.G(x)], group.G(x)[0]
        for sign in (1, -1):
            j = 1
            while True:
                g = group.G(x + sign * h * np.arange(j, j + 16))
                low = np.nonzero(g < max(top, g.max()) - DROP)[0]
                parts.append(g[:low[0]] if len(low) else g)
                top = max(top, g.max())
                if len(low):
                    break
                j += 16
        new = total(np.concatenate(parts)) + np.log(h) - 0.5 * np.log(2 * np.pi)
        if old is not None and abs(new - old) < 1e-8:
            return new
        old, h = new, h / 2
    return old


def draw(rng, largest, nu_range):
    n = int(np.exp(rng.uniform(0, np.log(60))))
    s = float(np.exp(rng.uniform(np.log(0.02), np.log(largest))))
    nu = float(np.exp(rng.uniform(*np.log(nu_range))))
    eta = rng.uniform(-2, 3) + np.round(rng.normal(size=n), 1) * rng.uniform(0, 0.6)
    mu = np.exp(np.minimum(eta + s * rng.normal() * 1.2, 5))
    c = CMP(mu, nu)
    y = np.empty(n, int)
    for i in range(n):
        k = np.arange(3000)
        a = c.t[i] * k - nu * LOGF[:3000]
        p = np.exp(a - a.max())
        y[i] = np.searchsorted(np.cumsum(p) / p.sum(), rng.random())
    return Group(y, eta, s, nu)


def trial(job):
    seed, largest, nu_range = job
    group = draw(np.random.default_rng(seed), largest, nu_range)
    boxes, best, R = covered(group)
    top = boxes[:, 1].max() + 1
    value, first, many = rule(group)
    length = (boxes[:, 1] - boxes[:, 0]).sum()
    w = min(start(group, boxes, best), 3 * length / many)  # finer than the last grid of the rule
    v = np.arange(-min(R, max(9.0, -boxes[0, 0] + 1)) , top, w / 7.3) + 0.37 * w / 7.3
    g = group.G(v)
    ref = total(g) + np.log(w / 7.3) - 0.5 * np.log(2 * np.pi)
    peaks = ((g[1:-1] > g[:-2]) & (g[1:-1] >= g[2:]) & (g[1:-1] > g.max() - 20)).sum()
    return abs(one_peak(group) - ref), abs(first - ref), abs(value - ref), many, peaks, group.lost


if __name__ == "__main__":
    many = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    lines = sys.argv[3].split(",") if len(sys.argv) > 3 else ["0", "1", "2", "3"]  # which ranges of nu
    largest = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
    with Pool(4) as pool:
        for k, (name, nus) in enumerate((("nu 0.1 to 1", (0.1, 1)), ("nu 1 to 5", (1, 5)), ("nu 5 to 10", (5, 10)), ("nu 10 to 20", (10, 20)))):
            if str(k) not in lines:
                continue
            o = np.array(pool.map(trial, [(i, largest, nus) for i in range(many)], chunksize=2), float)
            print(f"{name:12s} {many} groups | more than one peak {100 * (o[:, 4] > 1).mean():.1f}% | one-peak rule {o[:, 0].max():.1e}, over 1e-6 in {(o[:, 0] > 1e-6).sum()}"
                  f" | first grid {o[:, 1].max():.1e} | rule {np.nanmax(o[:, 2]):.1e} | points {np.median(o[:, 3]):.0f}, most {o[:, 3].max():.0f}"
                  f" | not settled {np.isnan(o[:, 2]).sum()} | too wide {int(o[:, 5].sum())}", flush=True)
