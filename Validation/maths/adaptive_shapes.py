"""Draws placed around each unit when coefficients are not normal. Needs NumPy and SciPy.

Every random term is written as a function T(v) of a standard normal v, and the places are found for v. The curvature at the peak
is taken without the second derivatives of T, which keeps it positive.
  A quarter of the draws stays where it was (a defensive mixture), or the share given by the environment variable KEPT.
MOVES says how often the places are then renewed from the weighted draws themselves.
  python3 adaptive_shapes.py check     against integrals on a fine grid
  python3 adaptive_shapes.py <logit|poisson> <normal|lognormal|uniform|triangular|mixed> [random coefficients]
"""
import os
import sys

import numpy as np
from scipy.special import logsumexp, ndtr, ndtri

from adaptive_draws import row_terms, WIDER
from many_draws import uniforms

KEPT = float(os.environ.get("KEPT", 0.25))
MOVES = int(os.environ.get("MOVES", 2))
# Not Sobol draws: with as many draws as the likelihood they would be the same stretch of the sequence, and the errors of all units would add up.
FIRST = os.environ.get("FIRST", "scrambled")
SHAPES = ("normal", "lognormal", "uniform", "triangular")


def term(shape, v, s):
    """The departure of the coefficient from its ordinary part, and its slope in v."""
    density = np.exp(-v * v / 2) / np.sqrt(2 * np.pi)
    if shape == "normal":
        return s * v, np.full_like(v, s)
    if shape == "lognormal":
        b = 0.3 * np.exp(s * v)
        return b, s * b
    low, high = ndtr(v), ndtr(-v)
    if shape == "uniform":
        return s * np.sqrt(3) * (low - high), 2 * np.sqrt(3) * s * density
    half = np.minimum(low, high)
    root = np.sqrt(2 * half)
    return s * np.sqrt(6) * np.where(v < 0, root - 1, 1 - root), s * np.sqrt(6) * density / np.maximum(root, 1e-300)


def terms(shapes, v, s):
    parts = [term(shape, v[..., k], s) for k, shape in enumerate(shapes)]
    return np.stack([p[0] for p in parts], -1), np.stack([p[1] for p in parts], -1)


def places(family, x, fixed, y, shapes, s):
    units, _, K = x.shape
    v = np.zeros((units, K))

    def height(v):
        eta = fixed + np.einsum("utk,uk->ut", x, terms(shapes, v, s)[0])
        return row_terms(family, y, np.clip(eta, -500, 500))[0].sum(1) - (v * v).sum(1) / 2

    now = height(v)
    for _ in range(100):
        value, slope = terms(shapes, v, s)
        _, first, curve = row_terms(family, y, fixed + np.einsum("utk,uk->ut", x, value))
        J = x * slope[:, None]
        H = np.einsum("utk,ut,utl->ukl", J, curve, J) + np.eye(K)
        step = np.linalg.solve(H, (np.einsum("utk,ut->uk", J, first) - v)[:, :, None])[:, :, 0]
        share = np.ones(units)
        for _ in range(30):
            new = height(v + share[:, None] * step)
            worse = ~(new >= now - 1e-12)
            if not worse.any():
                break
            share[worse] /= 2
        share[worse] = 0
        v = v + share[:, None] * step
        now = height(v)
        if abs(share[:, None] * step).max() < 1e-8:
            break
    return v, WIDER * np.linalg.cholesky(np.linalg.inv(H))


def mixture(z, m, C, kept=KEPT):
    """The first part of the draws stays where it is, the rest is placed. The weight phi / (kept phi + (1 - kept) q) is at most 1 / kept."""
    stay = round(kept * z.shape[1])
    v = m[:, None] + z @ C.transpose(0, 2, 1)
    v[:, :stay] = z[:, :stay]
    back = np.linalg.solve(C, (v - m[:, None]).transpose(0, 2, 1))
    q = -(back**2).sum(1) / 2 - np.log(np.diagonal(C, axis1=1, axis2=2)).sum(1)[:, None]
    own = -(v**2).sum(2) / 2
    if stay == 0:
        return v, own - q
    return v, own - np.logaddexp(np.log(stay / z.shape[1]) + own, np.log(1 - stay / z.shape[1]) + q)


def renewed(g, v, m, C):
    """New places from the weighted mean and spread of draws, held back towards the old ones where few draws count."""
    share = np.exp(g - logsumexp(g, axis=1)[:, None])
    count, K = 1 / (share**2).sum(1), v.shape[2]
    mean = np.einsum("ur,urk->uk", share, v)
    off = v - mean[:, None]
    spread = (off * share[:, :, None]).transpose(0, 2, 1) @ off
    trust = (count / (count + 2 * K))[:, None, None]
    spread = trust * spread * WIDER**2 + (1 - trust) * (C @ C.transpose(0, 2, 1))
    return trust[:, :, 0] * mean + (1 - trust[:, :, 0]) * m, np.linalg.cholesky(spread)


def moved(family, x, fixed, y, shapes, s, m, C, R=512):
    units, _, K = x.shape
    m, C, block = m.copy(), C.copy(), max(1, 40000 // R)
    for first in range(0, units, block):
        u = slice(first, min(units, first + block))
        v, weight = mixture(ndtri(uniforms(FIRST, len(x[u]), R, K, first, 77)), m[u], C[u])
        eta = fixed[u][:, :, None] + x[u] @ terms(shapes, v, s)[0].transpose(0, 2, 1)
        g = row_terms(family, y[u][:, :, None], np.clip(eta, -500, 500))[0].sum(1) + weight
        m[u], C[u] = renewed(g, v, m[u], C[u])
    return m, C


def simulated(family, x, fixed, y, shapes, s, R, seed, adaptive):
    units, _, K = x.shape
    m, C = places(family, x, fixed, y, shapes, s) if adaptive else (np.zeros((units, K)), np.broadcast_to(np.eye(K), (units, K, K)))
    for _ in range(MOVES if adaptive else 0):
        m, C = moved(family, x, fixed, y, shapes, s, m, C)
    total, fewest, block = 0.0, np.inf, max(1, 40000 // R)
    for first in range(0, units, block):
        u = slice(first, min(units, first + block))
        z = ndtri(uniforms("sobol", len(x[u]), R, K, first, seed))
        v, weight = z, 0.0
        if adaptive:
            v, weight = mixture(z, m[u], C[u])
        eta = fixed[u][:, :, None] + x[u] @ terms(shapes, v, s)[0].transpose(0, 2, 1)
        g = row_terms(family, y[u][:, :, None], np.clip(eta, -500, 500))[0].sum(1) + weight
        log = logsumexp(g, axis=1)
        total += (log - np.log(R)).sum()
        fewest = min(fewest, np.exp(2 * log - logsumexp(2 * g, axis=1)).min())
    return total, fewest


def check():
    """Two random coefficients leave an integral that a fine grid gives almost exactly."""
    v = np.linspace(-8.5, 8.5, 681)
    grid = np.stack(np.meshgrid(v, v, indexing="ij"), -1).reshape(-1, 2)
    weight = -(grid**2).sum(1) / 2
    weight -= logsumexp(weight)
    failed = 0
    for family in ("logit", "poisson"):
        for shape in SHAPES:
            rng, shapes, s = np.random.default_rng(8), (shape, shape), 0.6
            x = rng.normal(size=(60, 8, 2))
            fixed = 0.3 + 0.5 * rng.normal(size=(60, 8))
            eta = fixed + np.einsum("utk,uk->ut", x, terms(shapes, rng.normal(size=(60, 2)), s)[0])
            y = (rng.poisson(np.exp(eta)) if family == "poisson" else rng.uniform(size=eta.shape) < 1 / (1 + np.exp(-eta))).astype(float)
            value = terms(shapes, grid, s)[0]
            exact = sum(logsumexp(row_terms(family, y[u][:, None], fixed[u][:, None] + x[u] @ value.T)[0].sum(0) + weight) for u in range(60))
            errors = [simulated(family, x, fixed, y, shapes, s, R, 1, True)[0] - exact for R in (512, 4096, 32768)]
            good = abs(errors[2]) < 0.003
            failed += not good
            print(f"{'ok    ' if good else 'FAILED'} {family:8s}{shape:11s}exact log L {exact:.5f}, error with 512, 4096 and 32768 draws " + " ".join(f"{e:+.5f}" for e in errors))
    print(f"{failed} failed")


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
        sys.exit()
    family, name = sys.argv[1:3]
    for K in ([int(sys.argv[3])] if len(sys.argv) > 3 else [5, 10]):
        shapes = [SHAPES[k % 4] if name == "mixed" else name for k in range(K)]
        s, rows, doubt = (0.8 if family == "poisson" else 1.6) / np.sqrt(K), {}, 0
        for data in range(3):
            rng = np.random.default_rng([5, K, data])
            x = rng.normal(size=(200, 10, K))
            fixed = (0.4 if family == "poisson" else 0.2) + 0.5 * rng.normal(size=(200, 10))
            eta = fixed + np.einsum("utk,uk->ut", x, terms(shapes, rng.normal(size=(200, K)), s)[0])
            y = (rng.poisson(np.exp(eta)) if family == "poisson" else rng.uniform(size=eta.shape) < 1 / (1 + np.exp(-eta))).astype(float)
            a, b = (simulated(family, x, fixed, y, shapes, s, 2**13, seed, True)[0] for seed in (101, 102))
            doubt = max(doubt, abs(a - b) / 2)
            for adaptive, R in ((False, 512), (False, 2048), (True, 128), (True, 512)):
                for seed in (1, 2):
                    value, fewest = simulated(family, x, fixed, y, shapes, s, R, seed, adaptive)
                    rows.setdefault((adaptive, R), []).append((value - (a + b) / 2, fewest))
        for (adaptive, R), v in rows.items():
            v = np.array(v)
            print(f"{family:8s}{name:11s}K={K:<3d}{'around each unit' if adaptive else 'ordinary        '}{R:5d} draws: error {np.sqrt((v[:, 0] ** 2).mean()):8.3f}, "
                  f"fewest effective {v[:, 1].min():6.1f}   (reference uncertain by {doubt:.4f})", flush=True)
