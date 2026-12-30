"""The multinomial probit for one row after another (Docs/Maths.md, section 12), compiled with Numba.

The integral (137) uses Gauss-Hermite points placed by the peak and curvature of its own integrand.
"""
import math

import numba
import numpy as np

NODES, WEIGHTS = np.polynomial.hermite_e.hermegauss(36)
LOGS = np.log(WEIGHTS) + NODES ** 2 / 2 - 0.5 * math.log(2 * math.pi)
ROOT, TAIL = math.sqrt(2), 0.5 * math.log(2 * math.pi)


@numba.njit(cache=True)
def log_normal(z):
    """log of the normal probability below z."""
    if z > -36:
        return math.log(0.5 * math.erfc(-z / ROOT))
    u = 1 / (z * z)
    return -0.5 * z * z - math.log(-z) - TAIL + math.log1p(-u * (1 - 3 * u * (1 - 5 * u)))


@numba.njit(cache=True)
def rows(index, y, second):
    """`index` is rows by categories without the base, y the outcomes. Gives log P and its first and second derivatives in the indices."""
    n, E = index.shape
    logs, g, H = np.empty(n), np.zeros((n, E)), np.zeros((n if second else 0, E, E))
    a, r, mean, D = np.empty(E), np.empty(E), np.empty(E), np.empty((E, E))
    square = np.empty((E, E))
    for i in range(n):
        own, m = index[i, y[i] - 1] if y[i] else 0.0, 0
        for c in range(E + 1):
            if c != y[i]:
                a[m] = ROOT * (own - (index[i, c - 1] if c else 0.0))
                for f in range(E):
                    D[m, f] = ROOT * ((y[i] == f + 1) - (c == f + 1))
                m += 1
        t = 0.0
        for _ in range(100):
            slope, bend = -t, 1.0
            for m in range(E):
                z = t + a[m]
                q = math.exp(-0.5 * z * z - TAIL - log_normal(z))
                slope += q
                bend += q * (z + q)
            t += slope / bend
            if not abs(slope / bend) > 1e-9:
                break
        s, total, top = 1 / math.sqrt(bend), 0.0, 0.0
        mean[:] = 0
        square[:] = 0
        for k in range(len(NODES)):
            v = t + s * NODES[k]
            height = LOGS[k] - 0.5 * v * v
            for m in range(E):
                z = v + a[m]
                below = log_normal(z)
                height += below
                r[m] = math.exp(-0.5 * z * z - TAIL - below)
            if k == 0:
                top = -0.5 * t * t
                for m in range(E):
                    top += log_normal(t + a[m])
            w = math.exp(height - top)
            total += w
            for m in range(E):
                mean[m] += w * r[m]
                if second:
                    square[m, m] -= w * r[m] * (v + a[m] + r[m])
                    for f in range(E):
                        square[m, f] += w * r[m] * r[f]
        logs[i] = top + math.log(total * s)
        for c in range(E):
            for m in range(E):
                g[i, c] += D[m, c] * mean[m] / total
        if second:
            for m in range(E):
                for f in range(E):
                    bend = square[m, f] / total - mean[m] * mean[f] / total ** 2
                    for c in range(E):
                        for d in range(E):
                            H[i, c, d] += D[m, c] * D[f, d] * bend
    return logs, g, H


def probit(index, y, second=False):
    """The same for an array of any shape whose last axis holds the categories. y has the shape of the others, or fits it."""
    shape, E = index.shape[:-1], index.shape[-1]
    logs, g, H = rows(np.ascontiguousarray(index).reshape(-1, E), np.broadcast_to(y, shape).ravel().astype(np.int64), second)
    return logs.reshape(shape), g.reshape(shape + (E,)), H.reshape(shape + (E, E)) if second else None


def shares(index):
    """All probabilities, the base first."""
    others = np.stack([np.exp(probit(index, c)[0]) for c in range(1, index.shape[-1] + 1)], axis=-1)
    return np.concatenate([1 - others.sum(axis=-1, keepdims=True), others], axis=-1)
