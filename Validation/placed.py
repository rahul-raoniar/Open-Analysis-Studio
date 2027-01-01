"""Draws placed around each unit (Docs/Maths.md, section 10), for validate_random.py and validate_multinomial.py.

The Sobol and Halton numbers come from maths/many_draws.py. A model keeps its own draws w for averages over the population. The likelihood
uses the placed ones, which belong to one set of columns and random coefficients, and are renewed until the estimates stay where they are.
"""
import os
import sys

import numpy as np
from scipy.special import logsumexp, ndtr, ndtri

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "maths"))
from many_draws import uniforms  # noqa: E402
from validate_slopes import slope  # noqa: E402

WIDER, STAY, FIRST = 1.2, 0.25, 512


def term(kind, v):
    """w = T(v) and its slope."""
    density = np.exp(-v * v / 2) / np.sqrt(2 * np.pi)
    if kind == "uniform":
        return np.sqrt(3) * (ndtr(v) - ndtr(-v)), 2 * np.sqrt(3) * density
    if kind == "triangular":
        root = np.sqrt(2 * ndtr(-abs(v)))
        return np.sqrt(6) * np.where(v < 0, root - 1, 1 - root), np.sqrt(6) * density / np.maximum(root, 1e-300)
    return v, np.ones_like(v)


def moved(z, m, C):
    """Draws of the mixture, and the logarithm of their weights."""
    stay = round(STAY * z.shape[1])
    v = m[:, None] + z @ C.transpose(0, 2, 1)
    v[:, :stay] = z[:, :stay]
    back = np.linalg.solve(C, (v - m[:, None]).transpose(0, 2, 1))
    near = -(back ** 2).sum(1) / 2 - np.log(np.diagonal(C, axis1=1, axis2=2)).sum(1)[:, None]
    own = -(v ** 2).sum(2) / 2
    return v, own - np.logaddexp(np.log(STAY) + own, np.log(1 - STAY) + near)


class Placing:
    """Goes before a class of models with coefficients drawn from w."""

    def prepare(self, draws):
        K = len(self.random)
        self.z, self.first = (ndtri(uniforms(kind, self.units, R, K, 0, seed)) for kind, R, seed in (("sobol", draws, 1), ("scrambled", FIRST, 77)))
        self.w = {j: term(self.kind[j], self.z[:, :, k])[0] for k, j in enumerate(self.random)}
        self.at, self.steps, self.log_weight = {}, 10, 0.0

    def key(self, p, columns, random):
        return tuple(columns), tuple(random), len(p)

    def likelihood(self, p, columns, random, want="score"):
        if not random:
            return super().likelihood(p, columns, random, want)
        own = self.w
        self.w, self.log_weight = self.at[self.key(p, columns, random)]
        try:
            return super().likelihood(p, columns, random, want)
        finally:
            self.w, self.log_weight = own, 0.0

    def rows_of(self, p, columns, random):
        """The log-likelihood of every unit as a function of its random parts, and the two derivatives of it."""
        used, b, r, _ = self.parts(p, columns, random)
        eta = self.offset + sum((self.X[:, j] * c for j, c in zip(used, b) if j not in random), np.zeros(self.n))
        Z = self.X[:, random]

        def value(part):
            total = np.zeros((self.units, part.shape[1]))
            np.add.at(total, self.group, self.rows(eta[:, None] + np.einsum("nk,nsk->ns", Z, part[self.group]), r))
            return total

        def derivatives(part):
            here = (eta + (Z * part[self.group]).sum(1))[:, None]
            first = self.score(here, r)[0]
            bend = self.bend(here, r)[:, 0] if hasattr(self, "bend") else np.maximum(0, -slope(lambda h: self.score(here + h, r)[0], 0.05))[:, 0]
            G, H = np.zeros((self.units, len(random))), np.zeros((self.units, len(random), len(random)))
            np.add.at(G, self.group, Z * first)
            np.add.at(H, self.group, Z[:, :, None] * Z[:, None, :] * bend[:, None, None])
            return G, H
        return value, derivatives

    def place(self, p, columns, random):
        used, b, _, spreads = self.parts(p, columns, random)
        K, places = len(random), [self.random.index(j) for j in random]
        L, mean = np.zeros((K, K)), np.array([b[used.index(j)] if j in used else 0.0 for j in random])
        for (j, l), g in self.factor(spreads, random).items():
            L[random.index(j), random.index(l)] = g
        kinds = [self.kind[j] for j in random]
        sign = np.array([{"positive": 1, "negative": -1}.get(k, 0) for k in kinds])

        def parts(v):
            """The random part of each coefficient, which includes its mean here, and the derivatives in v."""
            pairs = [term(kind, v[..., k]) for k, kind in enumerate(kinds)]
            total = mean + np.stack([a for a, _ in pairs], -1) @ L.T
            total = np.where(sign == 0, total, sign * np.exp(np.where(sign == 0, 0, total)))
            return total, np.where(sign == 0, 1, total)[..., None] * L * np.stack([a for _, a in pairs], -1)[..., None, :]
        value, derivatives = self.rows_of(p, columns, random)
        v = np.zeros((self.units, K))
        height = lambda v: value(parts(v)[0][:, None])[:, 0] - (v ** 2).sum(1) / 2

        def curve(v):
            part, D = parts(v)
            G, H = derivatives(part)
            return np.einsum("ua,uak->uk", G, D) - v, np.eye(K) + D.transpose(0, 2, 1) @ H @ D
        now, moving = height(v), np.ones(self.units, bool)
        for _ in range(100):
            G, H = curve(v)
            step, share = np.linalg.solve(H, G[:, :, None])[:, :, 0], np.where(moving, 1.0, 0.0)
            for _ in range(30):
                new = height(v + share[:, None] * step)
                worse = moving & ~(new >= now - 1e-12)
                if not worse.any():
                    break
                share[worse] /= 2
            share[worse] = 0
            v = v + share[:, None] * step
            now = np.where(share > 0, new, now)
            moving = moving & (share * abs(step).max(1) >= 1e-10)
            if not moving.any():
                break
        m, C = v, np.linalg.cholesky(WIDER ** 2 * np.linalg.inv(curve(v)[1]))
        for _ in range(2):
            v, weight = moved(self.first[:, :, places], m, C)
            g = value(parts(v)[0]) + weight
            share = np.exp(g - logsumexp(g, axis=1, keepdims=True))
            count = 1 / (share ** 2).sum(1)
            middle = np.einsum("ur,urk->uk", share, v)
            off = v - middle[:, None]
            trust = (count / (count + 2 * K))[:, None, None]
            C = np.linalg.cholesky(trust * WIDER ** 2 * np.einsum("ur,urk,url->ukl", share, off, off) + (1 - trust) * (C @ C.transpose(0, 2, 1)))
            m = trust[:, :, 0] * middle + (1 - trust[:, :, 0]) * m
        v, weight = moved(self.z[:, :, places], m, C)
        self.at[self.key(p, columns, random)] = {j: term(self.kind[j], v[:, :, k])[0] for k, j in enumerate(random)}, weight

    def begin(self, columns, random, tied):
        """Where to start: the full model without what is missing here, or the model without random coefficients."""
        size = 1 / np.sqrt(np.mean(self.X ** 2, axis=0))
        everything = tuple(range(self.X.shape[1]))
        full = self.known.get((everything, tuple(self.random), not self.is_tied(self.random)))
        entries = self.entries(random)
        if full is None:
            if tied:
                p = self.best(columns, random, True)[0]
                k = len(p) - len(random)
                own = dict(zip(random, np.exp(p[k:])))
                return np.concatenate([p[:k], [own[j] if j == l else 0.0 for j, l in entries]])
            p, used = self.best(columns, [])[0].copy(), self.parts(np.zeros(99), columns, [])[0]
            for j in random:
                if self.kind[j] in ("positive", "negative"):
                    b = p[used.index(j)] * (1 if self.kind[j] == "positive" else -1)
                    p[used.index(j)] = np.log(b if b > 0 else 0.1 * size[j])
            unit = np.exp(-p[len(used)]) if self.is_duration and self.q else 1
            return np.concatenate([p, [np.log(0.5 * (1 if self.kind[j] in ("positive", "negative") else size[j] * unit)) for j in random]])
        used, b, r, spreads = self.parts(full[0], everything, self.random)
        plain = self.best(columns, [])[0]
        head = [b[used.index(j)] if j in random or self.kind.get(j) not in ("positive", "negative") else plain[i]
                for i, j in enumerate(self.parts(plain, columns, [])[0])]
        G = self.factor(spreads, self.random)
        S = np.array([[sum(G.get((a, c), 0) * G.get((l, c), 0) for c in self.random) for l in random] for a in random])
        if not tied:
            return np.concatenate([head, r, np.log(np.diag(S)) / 2])
        L = np.linalg.cholesky(S)
        return np.concatenate([head, r, [L[random.index(j), random.index(l)] for j, l in entries]])

    def best(self, columns, random, apart=False):
        apart = apart or not self.is_tied(random)
        key = tuple(columns), tuple(random), apart
        if not random:
            return super().best(columns, random, apart)
        if key in self.known:
            return self.known[key]
        p, last = self.begin(columns, random, not apart), -np.inf
        for _ in range(60):
            self.place(p, columns, random)
            p, se, value = self.climb(columns, random, p)
            if abs(value - last) < 0.05:
                break
            last = value
        # A spread is lost if the likelihood is no lower without it. The model is then the one in which that coefficient is fixed.
        for a, j in enumerate(random if apart else []):
            without = p.copy()
            without[len(p) - len(random) + a] = -40
            if self.likelihood(without, columns, random)[0] >= value - 1e-6:
                self.known[key] = None, self.best(columns, [i for i in random if i != j])[1]
                return self.known[key]
        # Rough second derivatives are enough: the steps end where the score is zero for the places of the same estimates. As new places
        # can push the estimates back and forth, the steps are those of Broyden (1965).
        self.place(p, columns, random)
        for h in (0.01 * np.minimum(se, 0.3), None):
            h = 0.01 * np.minimum(se, 0.3) if h is None else h
            H = np.array([(self.likelihood(p + a, columns, random)[1] - self.likelihood(p - a, columns, random)[1]) / (2 * h[j]) for j, a in enumerate(np.diag(h))])
            V = np.linalg.inv(-(H + H.T) / 2)
            se = np.sqrt(np.diag(V))

        def step(p):
            self.place(p, columns, random)
            return V @ self.likelihood(p, columns, random)[1] / se
        f, B = step(p), -np.eye(len(p))
        for _ in range(100):
            if abs(f).max() < 1e-9:
                break
            dx = -B @ f
            dx /= max(1, abs(dx).max())
            p = p + dx * se
            new = step(p)
            By = B @ (new - f)
            B += np.outer(dx - By, dx @ B) / (dx @ By)
            f = new
        value, score = self.likelihood(p, columns, random)
        assert abs(f).max() < 1e-8 and abs(score * se).max() < 1e-7, "the climb has not ended"
        self.known[key] = p, value
        return self.known[key]
