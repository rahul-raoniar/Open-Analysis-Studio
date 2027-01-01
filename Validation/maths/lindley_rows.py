"""Checks of the negative binomial-Lindley row with a group effect (Docs/Maths.md, section 19).

1. The row probability, with the Lindley term integrated out, is log-concave in the index.
2. The app's rule for that integral against a much finer one.
3. Chebyshev series in the index, for each count, against the integral itself.
Usage: lindley_rows.py [places]
"""
import sys

import numpy as np
from scipy.special import digamma, gammaln

THETA = np.sqrt(2)


def nb(y, eta, log_alpha):
    """The log-probability and its derivatives in the index and log alpha: l, l1, l2, l11, l12, l22 by formula or difference."""
    a = np.exp(-log_alpha)
    return gammaln(y + a) - gammaln(a) - gammaln(y + 1) + a * (np.log(a) - np.logaddexp(np.log(a), eta)) + y * (eta - np.logaddexp(np.log(a), eta))


def weight(u):
    return 2 * np.log(THETA) - np.log1p(THETA) + np.log1p(np.exp(u)) - THETA * np.exp(u) + u


def fine(y, eta, la, size=6001):
    """An even grid wide enough for every index at once."""
    u = np.linspace(-45, 12, size)
    g = weight(u) + nb(y, np.asarray(eta)[..., None] + u, la)
    top = g.max(-1, keepdims=True)
    return (top[..., 0] + np.log(np.exp(g - top).sum(-1))) + np.log(u[1] - u[0])


def app(y, eta, la):
    """The rule of the app: a step from the curvature at the peak."""
    mu, al = np.exp(eta), np.exp(la)
    b = THETA + mu
    peak = 2 * (y + 2) / (b + np.sqrt(b * b + 4 * al * mu * THETA * (y + 2)))
    curvature = THETA * peak + 1 / (1 / max(y, 1) + al)
    h = min(0.2, 1 / (1.6 * np.sqrt(curvature)))
    k = round(np.log(peak) / h) + np.arange(-400, 401)
    g = weight(k * h) + nb(y, eta + k * h, la)
    return np.log(h) + g.max() + np.log(np.exp(g - g.max()).sum())


if __name__ == "__main__":
    places = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    rng = np.random.default_rng(1)
    # 1. For every u, the logarithm of the density of log(epsilon) bends down: e/(1+e)^2 < sqrt(2) e.
    e = np.logspace(-20, 6, 100001)
    assert np.all(1 / (1 + e) ** 2 < THETA)
    worst = -np.inf
    for _ in range(300):
        y, la = rng.choice([0, 1, 2, 5, 20, 100, 1000]), rng.uniform(-10, 3)
        eta = np.linspace(-12, 12, 241)
        f = fine(y, eta, la)
        bend = f[2:] - 2 * f[1:-1] + f[:-2]
        worst = max(worst, bend.max())
    print(f"1. largest second difference of 300 curves, which must not be above 0: {worst:.1e}")
    # 2.
    errors = []
    for _ in range(places):
        y, la, eta = rng.choice([0, 1, 2, 5, 20, 100, 1000, 5000]), rng.uniform(-12, 4), rng.uniform(-10, 10)
        a, b = app(y, eta, la), fine(y, eta, la, 60001)
        errors.append((abs(a - b) / max(1, abs(b)), y, la, eta))
    errors.sort(reverse=True)
    print("2. rule of the app, largest errors:", [(f"{e:.1e}", int(y), round(la, 1), round(eta, 1)) for e, y, la, eta in errors[:4]])
    # 3.
    for width, terms in ((1, 12), (1, 16), (0.5, 10), (0.5, 12), (0.5, 14)):
        nodes = np.cos(np.pi * (np.arange(terms) + 0.5) / terms)
        worst = (0,)
        for y in (0, 1, 3, 10, 50, 300, 3000):
            for la in (-10, -5, -2, 0, 2, 4):
                low = np.arange(-10, 10, width)
                f = fine(y, low[:, None] + width / 2 * (1 + nodes), la)
                T = 2 / terms * np.cos(np.pi * np.arange(terms)[:, None] * (np.arange(terms) + 0.5) / terms)
                T[0] /= 2
                c = f @ T.T
                x = np.linspace(-0.98, 0.97, 7)
                series = c @ np.cos(np.arange(terms)[:, None] * np.arccos(x))
                exact = fine(y, low[:, None] + width / 2 * (1 + x), la)
                err = abs(series - exact) / np.maximum(1, abs(exact))
                worst = max(worst, (err.max(), y, la))
        print(f"3. width {width}, {terms} terms: largest error {worst[0]:.1e} at count {worst[1:]}")
