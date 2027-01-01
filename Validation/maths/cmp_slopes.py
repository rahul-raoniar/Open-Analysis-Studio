"""Checks of section 17 of Docs/Maths.md. Needs NumPy.

1. No point of random boxes lies above the bound (188).
2. The gradient of a group by (151) with (187), against differences of its log-likelihood on a fine grid.
    python3 cmp_slopes.py
"""
import numpy as np

from cmp_grid import CMP, LOGF
from cmp_slopes_grid import draw


def bound(boxes=1800, groups=6):
    rng, closest = np.random.default_rng(7), np.inf
    for k in range(groups):
        group = draw(rng, 2 + k % 2, 1.5, [(0.1, 1), (1, 5), (5, 10)][k % 3], k % 3 == 0)
        group.turn(np.zeros(group.d))
        M, H = rng.normal(size=(boxes // groups, group.d)) * 4, np.exp(rng.uniform(-6, 1, (boxes // groups, group.d)))
        top = group.bound(M, H)
        for _ in range(30):  # points inside, half of them at corners
            t = np.where(rng.random(M.shape) < 0.5, np.sign(rng.normal(size=M.shape)), rng.uniform(-1, 1, M.shape))
            closest = min(closest, (top - group.G(M + t * H)).min())
    print(f"{boxes} boxes: the bound is never below a point by more than {max(0, -closest):.1e}")
    assert closest > -1e-9


def gradient():
    rng = np.random.default_rng(3)
    n, k, counts = 12, np.arange(-35, 36) * 0.2, np.arange(160)
    x = np.column_stack([np.ones(n), rng.normal(size=n)])
    V = np.array([(a, b) for a in k for b in k])
    y = rng.poisson(3, n)

    def group(p, what="value"):
        G = np.array([[np.exp(p[3]), 0], [p[4], np.exp(p[5])]])
        nu, eta = np.exp(p[2]), (x @ p[:2])[:, None] + x @ G @ V.T
        inside = np.minimum(eta, 3.8)  # larger means have no weight here
        parts = CMP(np.exp(inside.ravel()), nu)
        q = np.exp(parts.t[:, None] * counts - nu * LOGF[:160] - parts.logZ[:, None])
        L = q @ LOGF[:160]
        C = (q @ (counts * LOGF[:160]) - np.exp(inside.ravel()) * L).reshape(eta.shape)
        t, Z, W, L = [a.reshape(eta.shape) for a in (parts.t, parts.logZ, parts.V, L)]
        h = np.where(eta > 3.8, -1e3, y[:, None] * t - Z - nu * LOGF[y][:, None]).sum(0) - (V * V).sum(1) / 2
        w = np.exp(h - h.max())
        if what == "value":
            return h.max() + np.log(w.sum())
        w /= w.sum()
        r = y[:, None] - np.exp(eta)
        one, two = r * np.exp(eta) / W, nu * (r * C / W - (LOGF[y][:, None] - L))
        d = lambda f: (w * f).sum()
        return np.array([d(one.sum(0)), d((x[:, 1:] * one).sum(0)), d(two.sum(0)), G[0, 0] * d(V[:, 0] * one.sum(0)),
                         d(V[:, 0] * (x[:, 1:] * one).sum(0)), G[1, 1] * d(V[:, 1] * (x[:, 1:] * one).sum(0))])

    p = np.array([0.9, 0.3, 0.4, -0.7, 0.15, -1.0])
    numeric = []
    for j in range(len(p)):
        e = np.eye(len(p))[j] * 1e-3
        numeric.append((8 * (group(p + e) - group(p - e)) - (group(p + 2 * e) - group(p - 2 * e))) / 12e-3)
    gap = np.abs(group(p, "gradient") - numeric).max()
    print(f"gradient of one group: largest difference {gap:.1e}")
    assert gap < 1e-8


if __name__ == "__main__":
    bound()
    gradient()
