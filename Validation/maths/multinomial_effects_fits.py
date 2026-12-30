"""How well random intercepts and slopes by group are found in a multinomial logit: section 11 of Docs/Maths.md. Needs NumPy.

Fits simulated data by Newton steps with (129) and (49). The integrals use Gauss-Hermite points placed by the mode and curvature (130) of
every group, which is enough for the small groups here; the largest difference from a finer rule is printed.
    python3 multinomial_effects_fits.py [data sets for each case] [case, or all]
"""
import itertools
import sys
from multiprocessing import Pool

import numpy as np

# name: categories, pairs (variable, category), standard deviations, groups. Variable 0 is the constant. Every correlation is 0.4.
CASES = {f"{label}, {J} groups": (C, pairs, sd, J) for label, C, pairs, sd, many in (
    ("3 categories, two intercepts", 3, [(0, 1), (0, 2)], [1, 1], (10, 20, 50, 100)),
    ("3 categories, two intercepts and a slope", 3, [(0, 1), (1, 1), (0, 2)], [1, 0.7, 1], (20, 50, 100)),
    ("4 categories, three intercepts", 4, [(0, 1), (0, 2), (0, 3)], [1, 1, 1], (20, 50, 100))) for J in many}
ROWS = 10


class Model:
    def __init__(self, X, y, C, pairs, points):
        self.X, self.y, self.C, self.pairs, self.d = X, y, C, pairs, len(pairs)  # X: J, n, q; y: J, n
        q = X.shape[2]
        self.free = q * (C - 1)
        self.e = [(k, l) for k in range(self.d) for l in range(k + 1)]
        self.category = np.array([c for c in range(1, C) for _ in range(q)] + [pairs[k][1] for k, _ in self.e])
        self.column = np.array(list(range(q)) * (C - 1) + [pairs[k][0] for k, _ in self.e])
        self.member = np.array([[self.category[a] == c for a in range(len(self.category))] for c in range(C)], float)  # C by parameters
        self.diagonal = np.array([False] * self.free + [k == l for k, l in self.e])
        self.D = (y[..., None] == np.arange(C)).astype(float)
        x, w = np.polynomial.hermite_e.hermegauss(points)
        self.nodes = np.array(list(itertools.product(x, repeat=self.d)))
        self.logw = np.log(np.array(list(itertools.product(w / w.sum(), repeat=self.d)))).sum(1) + (self.nodes**2).sum(1) / 2
        self.modes = np.zeros((len(y), self.d))

    def gamma(self, t):
        G = np.zeros((self.d, self.d))
        for a, (k, l) in enumerate(self.e):
            G[k, l] = np.exp(t[self.free + a]) if k == l else t[self.free + a]
        return G

    def value(self, t, full=True):
        J, n, q = self.X.shape
        G = self.gamma(t)
        B = np.column_stack([np.zeros(q), t[:self.free].reshape(self.C - 1, q).T])
        fixed = self.X @ B
        A = np.zeros((J, n, self.C, self.d))
        for k, (j, c) in enumerate(self.pairs):
            A[:, :, c] += self.X[:, :, [j]] * G[k]
        v = self.modes.copy()

        def shares(v):
            e = fixed + np.einsum("jncd,jd->jnc", A, v)
            p = np.exp(e - e.max(2, keepdims=True))
            return e, p / p.sum(2, keepdims=True)

        def height(v):
            e, p = shares(v)
            return -(v**2).sum(1) / 2 + (self.D * np.log(np.maximum(p, 1e-300))).sum((1, 2))

        for _ in range(60):
            _, p = shares(v)
            bar = np.einsum("jnc,jncd->jnd", p, A)
            N = np.eye(self.d) + np.einsum("jnc,jncd,jnce->jde", p, A, A) - np.einsum("jnd,jne->jde", bar, bar)
            slope = -v + np.einsum("jnc,jncd->jd", self.D - p, A)
            step = np.linalg.solve(N, slope[..., None])[..., 0]
            if np.abs(step).max() < 1e-9:
                break
            size, before = np.ones(J), height(v)
            for _ in range(30):
                low = height(v + size[:, None] * step) < before - 1e-9
                if not low.any():
                    break
                size[low] /= 2
            v = v + size[:, None] * step
        self.modes = v
        K = np.linalg.cholesky(np.linalg.inv(N))
        V = v[:, None] + np.einsum("jde,re->jrd", K, self.nodes)
        e = fixed[:, None] + np.einsum("jncd,jrd->jrnc", A, V)
        top = e.max(3, keepdims=True)
        p = np.exp(e - top)
        total = p.sum(3, keepdims=True)
        p /= total
        g = self.logw - (V**2).sum(2) / 2 + (self.D[:, None] * (e - top - np.log(total))).sum((2, 3))
        g += np.log(np.diagonal(K, axis1=1, axis2=2)).sum(1)[:, None]
        most = g.max(1, keepdims=True)
        w = np.exp(g - most)
        logL = (most[:, 0] + np.log(w.sum(1))).sum()
        if not full:
            return logL
        w /= w.sum(1, keepdims=True)
        move = np.ones((J, V.shape[1], len(t)))
        for a, (k, l) in enumerate(self.e):
            move[:, :, self.free + a] = V[:, :, l] * (G[k, k] if k == l else 1)
        XX = self.X[:, :, self.column]
        P = p[..., self.category]                                       # J, R, n, parameters
        O = move[:, :, None] * XX[:, None]
        s = ((self.D[:, None][..., self.category] - P) * O).sum(2)
        PO = P * O
        root = np.sqrt(w)[:, :, None, None]
        same = self.member.T @ self.member
        flat = lambda a: a.reshape(-1, len(t))
        H = flat(root * PO).T @ flat(root * PO) - same * (flat(root**2 * PO).T @ flat(O))
        mean = np.einsum("jr,jrt->jt", w, s)
        H += np.einsum("jr,jrs,jrt->st", w, s, s, optimize=True) - mean.T @ mean + np.diag(self.diagonal * mean.sum(0))
        return logL, mean.sum(0), H

    def climb(self, t):
        L, g, H = self.value(t)
        for _ in range(80):
            values, vectors = np.linalg.eigh(-H)
            step = vectors @ ((vectors.T @ g) / np.maximum(np.abs(values), 1e-3))
            step *= min(1, 1.5 / np.abs(step).max())
            while np.abs(step).max() > 1e-9:
                trial = self.value(t + step)
                if trial[0] >= L - 1e-10:
                    break
                step /= 2
            else:
                break
            t, (L, g, H) = t + step, trial
            if t[self.free:][[k == l for k, l in self.e]].min() < -6:
                return t, L, None
            if np.abs(step).max() < 1e-7:
                break
        return t, L, H


def one(job):
    name, seed = job
    C, pairs, sd, J = CASES[name]
    d = len(pairs)
    rng = np.random.default_rng([seed, sorted(CASES).index(name)])
    R = np.full((d, d), 0.4) + 0.6 * np.eye(d)
    G = np.linalg.cholesky(np.outer(sd, sd) * R)
    X = np.stack([np.ones((J, ROWS)), rng.normal(size=(J, ROWS))], 2)
    B = np.array([[0.3, -0.4, 0.1], [0.6, -0.5, 0.3]])[:, :C - 1]
    u = rng.normal(size=(J, d)) @ G.T
    e = np.concatenate([np.zeros((J, ROWS, 1)), X @ B], 2)
    for k, (j, c) in enumerate(pairs):
        e[:, :, c] += X[:, :, j] * u[:, [k]]
    y = (e + rng.gumbel(size=e.shape)).argmax(2)
    M = Model(X, y, C, pairs, 7 if d == 3 else 9)
    start = np.concatenate([np.zeros(M.free), [np.log(0.5) if k == l else 0.0 for k, l in M.e]])
    t, L, H = M.climb(start)
    S = M.gamma(t) @ M.gamma(t).T
    sds = np.sqrt(np.diag(S))
    low = np.tril_indices(d, -1)
    rho = (S / np.outer(sds, sds))[low]
    if H is None or np.linalg.eigvalsh(-H)[0] < 1e-6 or np.abs(rho).max() > 0.999:
        return name, None
    fine = Model(X, y, C, pairs, 13 if d == 3 else 25).value(t, False)
    cov = np.linalg.inv(-H)

    def scale(t):  # log standard deviations and artanh of the correlations
        S = M.gamma(t) @ M.gamma(t).T
        s = np.sqrt(np.diag(S))
        return np.concatenate([np.log(s), np.arctanh((S / np.outer(s, s))[low])])

    slopes = np.array([(scale(t + h) - scale(t - h)) / 2e-5 for h in 1e-5 * np.eye(len(t))]).T
    se = np.concatenate([np.sqrt(np.diag(cov))[:M.free], np.sqrt(np.diag(slopes @ cov @ slopes.T))])
    est = np.concatenate([t[:M.free], scale(t)])
    truth = np.concatenate([B.T.ravel(), np.log(sd), np.full(len(rho), np.arctanh(0.4))])
    return name, np.abs(est - truth) < 1.959964 * se, sds / np.array(sd), rho, abs(L - fine), M.free, d


if __name__ == "__main__":
    many = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    names = [n for n in CASES if len(sys.argv) < 3 or sys.argv[2] in n]
    with Pool(6) as pool:
        results = pool.map(one, [(n, s) for n in names for s in range(many)], chunksize=2)
    print(f"{many} data sets for each case, {ROWS} rows in each group, correlations 0.4")
    print(f"{'':54}on the boundary   95% limits cover: b   SD      correlation   mean SD / true   mean correlation   error of log L")
    for name in names:
        rows = [r for r in results if r[0] == name]
        good = [r for r in rows if r[1] is not None]
        f, d = good[0][5:]
        hit = np.array([r[1] for r in good])
        print(f"{name:54}{100 * (1 - len(good) / len(rows)):6.1f}%{100 * hit[:, :f].mean():22.1f}%{100 * hit[:, f:f + d].mean():7.1f}%{100 * hit[:, f + d:].mean():10.1f}%"
              f"{np.mean([r[2] for r in good]):15.3f}{np.mean([r[3] for r in good]):19.3f}{max(r[4] for r in good):19.1e}")
