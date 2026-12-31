"""How well the random intercepts of zero-inflated counts are found: section 13 of Docs/Maths.md. Needs NumPy.

Fits simulated data by Newton steps with (151) and (152). The integrals are sums over a fixed grid, which is enough for the small
groups here; the largest difference from a finer grid is printed.
    python3 zero_inflated_fits.py [data sets for each case] [words that a case must contain]
"""
import os
import sys
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
import numpy as np

ROWS = 10
STEPS = (0.1, 0.4)
B, G, ALPHA, SD = [0.8, 0.4], [-0.6, 0.5], 0.5, [0.6, 1.0]
CASES = {f"{'NB' if nb else 'Poisson'}, {part}, {J} groups": (nb, on, J)
         for nb in (False, True) for part, on in (("count part", (1, 0)), ("extra-zero part", (0, 1)), ("both parts", (1, 1))) for J in (20, 50, 100)}


def softplus(x):
    return np.logaddexp(0, x)


class Model:
    """X, Z: J by n by columns; y: J by n. Parameters: b, g, log alpha (NB), log sigma of each random intercept."""

    def __init__(self, X, Z, y, nb, on, fine=1.0):
        self.X, self.Z, self.y, self.nb, self.on = X, Z, y, nb, on
        self.k, self.m = X.shape[2], Z.shape[2]
        axes = [np.arange(-6, 6.001, step / fine) if o else np.zeros(1) for o, step in zip(on, STEPS)]
        self.V = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 2)
        self.w = sum(np.log(step / fine) - 0.5 * np.log(2 * np.pi) for o, step in zip(on, STEPS) if o) - (self.V**2).sum(1) / 2
        self.zero = (y == 0)[..., None]
        top = int(y.max())
        self.below = (y[..., None] > np.arange(max(top, 1))).astype(float)  # terms k < y
        self.K = np.arange(max(top, 1))
        self.lgamma = np.array([np.log(np.arange(1, v + 1)).sum() for v in range(top + 1)])[y]

    def value(self, t, full=False):
        k, m, q = self.k, self.m, int(self.nb)
        s = np.exp(t[k + m + q:])
        sd = [s[0] if self.on[0] else 0.0, s[-1] if self.on[1] else 0.0]
        u1, u2 = sd[0] * self.V[:, 0], sd[1] * self.V[:, 1]
        e = np.minimum((self.X @ t[:k])[..., None] + u1, 50)
        g = (self.Z @ t[k:k + m])[..., None] + u2
        mu, y = np.exp(e), self.y[..., None]
        if q:
            a = np.exp(t[k + m])
            D = 1 + a * mu
            f0 = -np.log(D) / a
            count = ((self.below * np.log1p(a * self.K)).sum(-1) - self.lgamma)[..., None] + y * e - (y + 1 / a) * np.log(D)
        else:
            f0, count = -mu, y * e - mu - self.lgamma[..., None]
        l = np.where(self.zero, np.logaddexp(g, f0), count) - softplus(g)
        joint = l.sum(1) + self.w
        high = joint.max(1, keepdims=True)
        P = np.exp(joint - high)
        total = P.sum(1, keepdims=True)
        value = (high + np.log(total)).sum()
        if not full:
            return value
        P /= total
        if q:
            c1, c11, c13 = (y - mu) / D, -mu * (1 + a * y) / D**2, -a * mu * (y - mu) / D**2
            c3 = (self.below * (a * self.K / (1 + a * self.K))).sum(-1)[..., None] + np.log(D) / a - (1 + a * y) * mu / D
            c33 = (self.below * (a * self.K / (1 + a * self.K) ** 2)).sum(-1)[..., None] + mu / D - np.log(D) / a - a * mu * (y - mu) / D**2
        else:
            c1, c11 = y - mu, -mu
            c13 = c3 = c33 = np.zeros_like(mu)
        p = 1 / (1 + np.exp(-g))
        R = np.where(self.zero, 1 / (1 + np.exp(np.clip(f0 - g, -700, 700))), 0)
        Q = 1 - R
        d1, d2, d3 = Q * c1, R - p, Q * c3
        W = {(0, 0): Q * c11 + R * Q * c1**2, (0, 1): -R * Q * c1, (0, 2): Q * c13 + R * Q * c1 * c3, (1, 1): R * Q - p * (1 - p),
             (1, 2): -R * Q * c3, (2, 2): Q * c33 + R * Q * c3**2}
        # Every parameter: the index it moves, its column (None for a standard deviation) and what the column is multiplied by.
        ones = np.ones_like(self.y, float)
        items = [(0, self.X[..., j], None) for j in range(k)] + [(1, self.Z[..., j], None) for j in range(m)] + ([(2, ones, None)] if q else [])
        items += ([(0, ones, u1)] if self.on[0] else []) + ([(1, ones, u2)] if self.on[1] else [])
        d = (d1, d2, d3)
        S = np.stack([np.einsum("jn,jnv->jv", col, d[i]) * (1 if u is None else u) for i, col, u in items], -1)
        Es = np.einsum("jv,jvp->jp", P, S)
        H = np.einsum("jv,jvp,jvq->pq", P, S, S, optimize=True) - Es.T @ Es
        for a_, (i, ci, ui) in enumerate(items):
            for b_, (l_, cl, ul) in enumerate(items[:a_ + 1]):
                inner = np.einsum("jn,jnv->jv", ci * cl, W[min(i, l_), max(i, l_)])
                if ui is not None:
                    inner = inner * ui
                if ul is not None:
                    inner = inner * ul
                h = (P * inner).sum()
                H[a_, b_] += h
                if a_ != b_:
                    H[b_, a_] += h
            if ui is not None:
                H[a_, a_] += Es[:, a_].sum()
        return value, Es.sum(0), H

    def climb(self, t):
        v, g, H = self.value(t, True)
        for _ in range(100):
            w, U = np.linalg.eigh(H)
            step = U @ ((U.T @ g) / np.maximum(np.abs(w), 1e-3 * np.abs(w).max()))
            step *= min(1, 1.0 / np.abs(step).max())
            size = 1.0
            while size > 1e-8:
                new = self.value(t + size * step)
                if np.isfinite(new) and new >= v - 1e-10:
                    break
                size /= 2
            t = t + size * step
            v, g, H = self.value(t, True)
            if t[self.k + self.m:].min() < -7 or np.abs(t).max() > 15:
                return v, t, H, "edge"
            if np.abs(g).max() < 1e-6:
                return v, t, H, "ok" if np.linalg.eigvalsh(H).max() < 0 else "flat"
        return v, t, H, "stopped"


def simulate(seed, nb, on, J):
    rng = np.random.default_rng(seed)
    x, z = rng.normal(size=(J, ROWS)), rng.integers(0, 2, (J, ROWS)).astype(float)
    v = rng.normal(size=(J, 2)) * SD * np.array(on)
    X, Z = np.stack([np.ones_like(x), x], -1), np.stack([np.ones_like(x), z], -1)
    mu = np.exp(X @ B + v[:, :1])
    if nb:
        mu = mu * rng.gamma(1 / ALPHA, ALPHA, mu.shape)
    return X, Z, rng.poisson(mu) * (rng.random((J, ROWS)) > 1 / (1 + np.exp(-(Z @ G + v[:, 1:]))))


def one(job):
    name, seed = job
    nb, on, J = CASES[name]
    X, Z, y = simulate(seed, nb, on, J)
    model = Model(X, Z, y, nb, on)
    truth = np.array(B + G + ([np.log(ALPHA)] if nb else []) + [np.log(s) for s, o in zip(SD, on) if o])
    base = [np.log(max(y[y > 0].mean() if (y > 0).any() else 1, 0.5)), 0, -1, 0]
    ends = [model.climb(np.array(base + ([a] if nb else []) + [np.log(s)] * sum(on), float)) for a, s in (((-1, 0.5), (0.5, 1.0)) if nb else ((0, 0.5), (0, 1.2)))]
    values = [e[0] for e in ends]
    v, t, H, state = ends[int(np.argmax(values))]
    peaks = abs(values[0] - values[1]) > 1e-3 and all(e[3] == "ok" for e in ends)
    if state == "stopped" and np.abs(model.value(t, True)[1]).max() < 1e-5:
        state = "ok"  # rounding keeps the slope from falling further
    if state != "ok":
        low = t[len(B + G):]
        if low[int(nb):].min() < -2:  # still sliding slowly towards a standard deviation of 0
            return dict(state="sigma", peaks=peaks)
        if state == "stopped" and np.abs(t[2:4]).max() > 5:
            return dict(state="extra", peaks=peaks)
        return dict(state=("sigma" if low[int(nb):].min() < -7 else "alpha" if nb and low[0] < -7 else "extra" if abs(t[2:4]).max() > 15 else state), peaks=peaks)
    se = np.sqrt(np.diag(np.linalg.inv(-H)))
    gap = abs(Model(X, Z, y, nb, on, 2.0).value(t) - v) if seed % 10 == 0 else 0
    return dict(state="ok", t=t, se=se, inside=np.abs(t - truth) < 1.96 * se, gap=gap, peaks=peaks)


def show(name, out):
    nb, on, J = CASES[name]
    good = [o for o in out if o["state"] == "ok"]
    lost = {k: sum(o["state"] == k for o in out) for k in ("sigma", "alpha", "extra", "edge", "flat", "stopped")}
    q = len(B + G)
    t, inside = np.array([o["t"] for o in good]), np.array([o["inside"] for o in good])
    names = ([("alpha", ALPHA)] if nb else []) + [(f"sigma {'count' if i == 0 else 'extra'}", SD[i]) for i in (0, 1) if on[i]]
    text = "; ".join(f"{n} {np.exp(t[:, q + i]).mean():.2f} for {true}, covered {100 * inside[:, q + i].mean():.0f}%" for i, (n, true) in enumerate(names))
    print(f"{name:31s} {len(good):4d} of {len(out)} fitted, lost {({k: v for k, v in lost.items() if v})} | coefficients covered {100 * inside[:, :q].mean(0).min():.0f} to "
          f"{100 * inside[:, :q].mean(0).max():.0f}%, bias {np.abs(t[:, :q].mean(0) - np.array(B + G)).max():.2f} | {text} | two peaks {sum(o['peaks'] for o in out)}"
          f" | grid {max(o['gap'] for o in good):.0e}", flush=True)


if __name__ == "__main__":
    many = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    with Pool(4) as pool:
        for name in (c for c in CASES if all(w in c for w in sys.argv[2:])):
            show(name, pool.map(one, [(name, 100 + i) for i in range(many)], chunksize=1))
