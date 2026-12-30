"""What draws placed around each unit's own coefficients would gain, compared with the ordinary ones. Needs NumPy and SciPy.

Unit u uses w = m_u + C_u z instead of z, where m_u is the peak of its integrand and C_u C_u' the inverse curvature there, widened a
little. The weight phi(w) / q(w) of each draw is a constant, so the likelihood stays a plain sum over draws. z comes from many_draws.py.
  python3 adaptive_draws.py check              against exact integrals, for single rows
  python3 adaptive_draws.py <logit|poisson>    prints the error of log L at the true parameters and the smallest number of effective draws, for panels of 200 units with 10 rows.
"""
import sys

import numpy as np
from scipy.special import expit, gammaln, log_expit, logsumexp, ndtri

from many_draws import uniforms

WIDER = 1.2


def data(family, K, seed, units=200, rows=10):
    rng, sd = np.random.default_rng([K, seed]), (0.8 if family == "poisson" else 1.6) / np.sqrt(K)
    z = rng.normal(size=(units, rows, K))
    z[:, :, 0] = 1
    fixed = (0.4 if family == "poisson" else 0.2) + 0.5 * rng.normal(size=(units, rows)) + 0.3 * z[:, :, 1:].sum(2)
    load = sd * z
    eta = fixed + np.einsum("utk,uk->ut", load, rng.normal(size=(units, K)))
    y = rng.poisson(np.exp(eta)) if family == "poisson" else rng.uniform(size=eta.shape) < expit(eta)
    return load, fixed, y.astype(float)


def row_terms(family, y, eta):
    """Log-likelihood of a row, its slope and minus its curvature."""
    if family == "poisson":
        mean = np.exp(eta)
        return y * eta - mean - gammaln(y + 1), y - mean, mean
    p = expit(eta)
    return log_expit(np.where(y > 0, eta, -eta)), y - p, p * (1 - p)


def places(family, load, fixed, y):
    """The peak of each unit's integrand by Newton's method, and the factor of its spread."""
    units, _, K = load.shape
    m = np.zeros((units, K))
    for _ in range(30):
        _, slope, curve = row_terms(family, y, fixed + np.einsum("utk,uk->ut", load, m))
        H = np.einsum("utk,ut,utl->ukl", load, curve, load) + np.eye(K)
        step = np.linalg.solve(H, (np.einsum("utk,ut->uk", load, slope) - m)[:, :, None])[:, :, 0]
        m += step / np.maximum(1, abs(step).max(1, keepdims=True))
    return m, WIDER * np.linalg.cholesky(np.linalg.inv(H))


def simulated(family, sample, R, seed, adaptive, kind="sobol"):
    load, fixed, y = sample
    units, _, K = load.shape
    m, C = places(*((family,) + sample)) if adaptive else (None, None)
    total, fewest, block = 0.0, np.inf, max(1, 40000 // R)
    for first in range(0, units, block):
        u = slice(first, min(units, first + block))
        z = ndtri(uniforms(kind, len(load[u]), R, K, first, seed))
        w, weight = z, 0.0
        if adaptive:
            w = m[u][:, None] + z @ C[u].transpose(0, 2, 1)
            weight = ((z**2).sum(2) - (w**2).sum(2)) / 2 + np.log(np.diagonal(C[u], axis1=1, axis2=2)).sum(1)[:, None]
        g = row_terms(family, y[u][:, :, None], fixed[u][:, :, None] + load[u] @ w.transpose(0, 2, 1))[0].sum(1) + weight
        log = logsumexp(g, axis=1)
        total += (log - np.log(R)).sum()
        fewest = min(fewest, np.exp(2 * log - logsumexp(2 * g, axis=1)).min())
    return total, fewest


def check():
    """One row per unit leaves a single integral, so that both kinds of draw can be compared with the exact log L."""
    v = np.linspace(-9, 9, 9001)
    weight = np.exp(-v * v / 2)
    for family in ("logit", "poisson"):
        for K in (2, 5, 10, 15):
            load, fixed, y = sample = data(family, K, 9, units=300, rows=1)
            wide = np.sqrt((load[:, 0] ** 2).sum(1))[:, None]
            exact = logsumexp(row_terms(family, y, fixed + wide * v)[0], b=weight / weight.sum(), axis=1).sum()
            each = [simulated(family, sample, R, 1, adaptive)[0] - exact for adaptive in (False, True) for R in (512, 8192)]
            print(f"{family}, {K} coefficients, exact log L {exact:.5f}; error with 512 and 8192 ordinary draws {each[0]:+.5f} {each[1]:+.5f}, "
                  f"placed draws {each[2]:+.5f} {each[3]:+.5f}")


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
        sys.exit()
    family, sets = sys.argv[1], 3
    for K in (5, 10, 15):
        rows = {}
        for s in range(sets):
            sample = data(family, K, s)
            a, b = (simulated(family, sample, 2**15, seed, True)[0] for seed in (101, 102))
            rows.setdefault("doubt", []).append(abs(a - b) / 2)
            for adaptive in (False, True):
                for R in (128, 512, 2048):
                    for seed in (1, 2):
                        value, fewest = simulated(family, sample, R, seed, adaptive)
                        rows.setdefault((adaptive, R), []).append((value - (a + b) / 2, fewest))
        print(f"{family}, {K} coefficients; reference uncertain by {max(rows.pop('doubt')):.4f}")
        for (adaptive, R), v in rows.items():
            v = np.array(v)
            print(f"    {'around each unit' if adaptive else 'ordinary        '} {R:5d} draws: root mean square error {np.sqrt((v[:, 0] ** 2).mean()):8.3f}, fewest effective draws {v[:, 1].min():7.1f}", flush=True)
