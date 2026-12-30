"""The integration rule of section 11 of Docs/Maths.md with the probabilities of section 12, tried on random groups.

log L_j of a multinomial probit with random effects by group, by the rule (131) and (51) and by a separate, finer grid that is moved sideways.
    python3 multinomial_probit_grid.py [groups for each line] [largest standard deviation]
"""
import os
import sys
from multiprocessing import Pool

import numpy as np
import scipy.special as sp

from multinomial_effects_grid import CASES, Group

ROOT = np.sqrt(2)


def log_p(full, y, E=25.0):
    """(137) by the rule (138) for many rows at once. full: rows by categories. Also the gradient and Hessian (139)."""
    n, C = full.shape
    own = full[np.arange(n), y]
    keep = np.arange(C)[None] != y[:, None]
    a = ROOT * (own[:, None] - full)[keep].reshape(n, C - 1)
    t = np.zeros(n)
    for _ in range(60):
        z = t[:, None] + a
        r = np.exp(-z * z / 2 - sp.log_ndtr(z)) / np.sqrt(2 * np.pi)
        step = (-t + r.sum(1)) / (1 + (r * (z + r)).sum(1))
        t += step
        if np.abs(step).max() < 1e-9:
            break
    h = np.pi * np.sqrt(2 / (C * E))
    points = t[:, None] + h * np.arange(-int(np.ceil(8.5 / h)), int(np.ceil(8.5 / h)) + 1)
    z = points[..., None] + a[:, None]
    logs = sp.log_ndtr(z)
    G = -points ** 2 / 2 + logs.sum(2)
    top = G.max(1, keepdims=True)
    w = np.exp(G - top)
    value = top[:, 0] + np.log(w.sum(1) * h / np.sqrt(2 * np.pi))
    return value, z, logs, w / w.sum(1, keepdims=True), keep


class ProbitGroup(Group):
    def around(self, v):
        full = self.eta + self.A @ v
        n, C = full.shape
        value, z, logs, w, keep = log_p(full, self.y)
        r = np.exp(-z * z / 2 - logs) / np.sqrt(2 * np.pi)
        mean = np.einsum("nq,nqm->nm", w, r)
        H = np.einsum("nq,nqm,nqk->nmk", w, r, r) - mean[:, :, None] * mean[:, None]
        H[:, np.arange(C - 1), np.arange(C - 1)] -= np.einsum("nq,nqm->nm", w, r * (z + r))
        others = self.A[keep].reshape(n, C - 1, self.d)
        change = ROOT * (self.A[np.arange(n), self.y][:, None] - others)        # how each a_m moves with v
        N = np.eye(self.d) - np.einsum("nmd,nmk,nke->de", change, H, change)
        return self.G(v[None])[0], -v + np.einsum("nm,nmd->d", mean, change), N

    def G(self, V):
        out = -0.5 * (V ** 2).sum(1) - 0.5 * self.d * np.log(2 * np.pi)
        n, C = self.eta.shape
        size = max(1, 20000 // n)
        for part in range(0, len(V), size):
            w = V[part:part + size]
            full = self.eta[None] + np.einsum("ncd,rd->rnc", self.A, w)
            out[part:part + size] += log_p(full.reshape(-1, C), np.tile(self.y, len(w)))[0].reshape(len(w), n).sum(1)
        return out


def group(rng, C, pairs, largest):
    n = int(np.exp(rng.uniform(0, np.log(60))))
    d = len(pairs)
    X = np.column_stack([np.ones(n), rng.normal(size=n)])
    root = np.tril(rng.normal(size=(d, d)))
    root /= np.linalg.norm(root, axis=1, keepdims=True)
    root *= np.exp(rng.uniform(np.log(0.02), np.log(largest), d))[:, None]
    A = np.zeros((n, C, d))
    for k, (variable, c) in enumerate(pairs):
        A[:, c] += X[:, [variable]] * root[k]
    eta = np.column_stack([np.zeros(n), rng.normal(size=(1, C - 1)) + X[:, [1]] * rng.normal(size=(1, C - 1))])
    e = eta + A @ rng.normal(size=d)
    return eta, A, (e + rng.normal(size=e.shape) / ROOT).argmax(1)


def one(job):
    name, seed, largest = job
    C, pairs = CASES[name]
    g = ProbitGroup(*group(np.random.default_rng([12, seed]), C, pairs, largest))
    first, value, points, h = g.rule()
    if value is None:
        return name, None, None, points
    fine = g.grid(h / 1.5, 0.21)[0]
    return name, abs(first[1] - fine), abs(value - fine), points


if __name__ == "__main__":
    many = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    largest = float(sys.argv[2]) if len(sys.argv) > 2 else 2
    names = [n for n in CASES if len(CASES[n][1]) == 2] + (["C = 4, three intercepts"] if len(sys.argv) > 3 else [])
    if len(sys.argv) > 3:
        names = names[-1:]
    with Pool(int(os.environ.get("JOBS", 3))) as pool:
        results = pool.map(one, [(n, i, largest) for n in names for i in range(many)], chunksize=1)
    print(f"multinomial probit, standard deviations 0.02 to {largest:g}, {many} groups of 1 to 60 rows for each line")
    for name in names:
        done = [r for r in results if r[0] == name and r[1] is not None]
        points = [r[3] for r in done]
        print(f"{name:46}first grid with centers {max(r[1] for r in done):.1e}   final {max(r[2] for r in done):.1e}   points: middle {int(np.median(points)):,}, largest {max(points):,}   stopped {many - len(done)}")
