"""What data can tell about a multinomial probit when every variable describes the row (Docs/Maths.md, section 12).

errors: the errors of the differences may have any covariance matrix, as in Train (2009, eq. 5.6). Three categories, one number as variable.
groups: independent errors, and correlated random intercepts of groups.
Usage: multinomial_probit_fits.py errors|groups <rows or groups> <data sets>
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.optimize as so
import scipy.special as sp

ROOT = np.sqrt(2)
B = np.array([[0.3, 0.6], [-0.2, -0.5]])
node, weight = np.polynomial.hermite_e.hermegauss(40)
weight = weight / np.sqrt(2 * np.pi)


def below(s, t, r):
    """P(u1 < s, u2 < t) for standard normal terms with correlation r: given u1, u2 is normal. Gauss-Legendre over the area below s."""
    x, w = LEGENDRE
    p = sp.ndtr(s)[:, None] * x
    return (sp.ndtr(s)[:, None] * w * sp.ndtr((t[:, None] - r * sp.ndtri(np.clip(p, 1e-300, 1))) / np.sqrt(1 - r * r))).sum(1)


LEGENDRE = (lambda x, w: ((x + 1) / 2, w / 2))(*np.polynomial.legendre.leggauss(32))


def observed(eta, y, S):
    """The probability of the observed one of three categories, whose errors against the base have covariance S."""
    a, b, v1, v2, c = eta[:, 0], eta[:, 1], S[0, 0], S[1, 1], S[0, 1]
    d, s1, s2, P = np.sqrt(v1 + v2 - 2 * c), np.sqrt(v1), np.sqrt(v2), np.empty(len(y))
    for k, (s, t, r) in enumerate([(-a / s1, -b / s2, c / s1 / s2), (a / s1, (a - b) / d, (v1 - c) / s1 / d), (b / s2, (b - a) / d, (v2 - c) / s2 / d)]):
        P[y == k] = below(s[y == k], t[y == k], r)
    return P


def errors(job):
    n, seed = job
    rng = np.random.default_rng([1, n, seed])
    x = np.column_stack([np.ones(n), rng.normal(size=n)])
    u = np.column_stack([np.zeros(n), x @ B.T]) + rng.normal(size=(n, 3)) / ROOT
    y = u.argmax(1)

    def value(p):
        s, r = np.exp(p[4]), np.tanh(p[5])
        return -np.log(np.maximum(observed(x @ p[:4].reshape(2, 2).T, y, np.array([[1, r * s], [r * s, s * s]])), 1e-300)).sum()
    fixed = so.minimize(lambda b: value(np.append(b, [0, np.arctanh(0.5)])), B.ravel(), method="BFGS", options={"gtol": 1e-3})
    fits = [so.minimize(value, np.append(fixed.x, start), method="BFGS", options={"maxiter": 100, "gtol": 1e-3}) for start in ([0, 0.55], [0.4, 0], [-0.4, 1])]
    best = min(fits, key=lambda f: f.fun)
    return np.exp(best.x[4]), np.tanh(best.x[5]), fixed.fun - best.fun, *(best.x[[1, 3]] / fixed.x[[1, 3]])


def rows(eta, y):
    """log P of the outcome and its derivatives in the indices, for independent errors of variance 1/2: the integral (137)."""
    full = np.concatenate([np.zeros(eta.shape[:-1] + (1,)), eta], axis=-1)
    own = np.take_along_axis(full, y[..., None], axis=-1)
    a = ROOT * (own - full)
    z = a[..., None, :] + node[:, None]
    logs = sp.log_ndtr(z)
    np.put_along_axis(logs, np.broadcast_to(y[..., None, None], logs.shape[:-1] + (1,)), 0, axis=-1)
    terms = weight * np.exp(logs.sum(-1))
    P = terms.sum(-1)
    ratio = np.exp(-z * z / 2 - logs) / np.sqrt(2 * np.pi)
    np.put_along_axis(ratio, np.broadcast_to(y[..., None, None], ratio.shape[:-1] + (1,)), 0, axis=-1)
    r = (terms[..., None] * ratio).sum(-2) / P[..., None]
    g = -ROOT * r
    np.put_along_axis(g, y[..., None], ROOT * r.sum(-1, keepdims=True), axis=-1)
    return np.log(P), g[..., 1:]


def groups(job):
    J, seed = job
    rng = np.random.default_rng([2, J, seed])
    n, group = 15 * J, np.repeat(np.arange(J), 15)
    x, L = np.column_stack([np.ones(n), rng.normal(size=n)]), 0.7 * np.array([[1, 0], [0.4, np.sqrt(0.84)]])
    y = (np.column_stack([np.zeros(n), x @ B.T + (rng.normal(size=(J, 2)) @ L.T)[group]]) + rng.normal(size=(n, 3)) / ROOT).argmax(1)
    q, w = np.polynomial.hermite_e.hermegauss(15)
    V, logs = np.array([[a, b] for a in q for b in q]), np.log(np.array([a * b for a in w for b in w]) / (2 * np.pi))

    def value(p):
        G = np.array([[np.exp(p[4]), 0], [p[5], np.exp(p[6])]])
        eta = (x @ p[:4].reshape(2, 2).T)[:, None, :] + (V @ G.T)[None]
        l, g = rows(eta, np.broadcast_to(y[:, None], eta.shape[:2]))
        total = np.add.reduceat(l, np.arange(0, n, 15)) + logs
        top = sp.logsumexp(total, axis=1, keepdims=True)
        g = g * np.exp(total - top)[group][:, :, None]
        score = np.append((x[:, :, None] * g.sum(1)[:, None, :]).sum(0).T.ravel(), [(g[:, :, 0] * V[:, 0]).sum() * G[0, 0], (g[:, :, 1] * V[:, 0]).sum(), (g[:, :, 1] * V[:, 1]).sum() * G[1, 1]])
        return -top.sum(), -score
    r = so.minimize(value, np.append(B.ravel(), [-0.5, 0.05, -0.5]), jac=True, method="BFGS", options={"gtol": 1e-4, "maxiter": 60})
    s2 = np.hypot(r.x[5], np.exp(r.x[6]))
    return np.exp(r.x[4]), s2, r.x[5] / s2, r.x[1], r.x[3]


if __name__ == "__main__":
    kind, size, sets = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    with ProcessPoolExecutor(int(os.environ.get("JOBS", 3))) as pool:
        R = np.array(list(pool.map({"errors": errors, "groups": groups}[kind], [(size, s) for s in range(sets)])))
    line = lambda v: " ".join(f"{z:7.2f}" for z in np.quantile(v, [0, 0.25, 0.5, 0.75, 1]))
    names = ["std. deviation of the second error (true 1)", "correlation (true 0.5)", "gain in log L over independent errors", "slope 1 / slope with independent errors", "slope 2 / the same"] if kind == "errors" \
        else ["sigma 1 (true 0.7)", "sigma 2 (true 0.7)", "correlation (true 0.4)", "slope 1 (true 0.6)", "slope 2 (true -0.5)"]
    print(f"{kind}, {size}, {sets} data sets: smallest, quartiles, largest")
    for name, column in zip(names, R.T):
        print(f"  {name:<44}{line(column)}")
    if kind == "errors":
        print("  outside 0.5 to 2, or correlation beyond 0.95:", int(((R[:, 0] < 0.5) | (R[:, 0] > 2) | (abs(R[:, 1]) > 0.95)).sum()))
