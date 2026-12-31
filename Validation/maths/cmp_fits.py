"""How well a random intercept is found with Conway-Maxwell-Poisson counts: section 14 of Docs/Maths.md. Needs NumPy.

Fits simulated data by Newton steps with (151) to (152) and (163). The integrals are sums over a fixed grid; the largest difference
from a grid twice as fine is printed.
    python3 cmp_fits.py [data sets for each case]
"""
import os
import sys
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
import numpy as np

from cmp_grid import CMP, LOGF

ROWS, B, SD = 10, np.array([0.8, 0.4]), 0.5
CASES = [(nu, J) for nu in (0.5, 2.0) for J in (10, 20, 50, 100)]


class Row:
    """The moments of (162) for a table of indices and one nu."""

    def __init__(self, eta, nu):
        shape, mu = eta.shape, np.exp(eta.ravel())
        c = CMP(mu, nu)
        size = int(min(4000, mu.max() + 12 * np.sqrt(mu.max() / min(nu, 1) + 1) + 60 / min(nu, 1)))
        y, f = np.arange(size), LOGF[:size]
        a = c.t[:, None] * y - nu * f
        top = a.max(1, keepdims=True)
        p = np.exp(a - top)
        Z = p.sum(1)
        p /= Z[:, None]
        self.last = p[:, -1].max()
        L = p @ f
        dy, dl = y - mu[:, None], f - L[:, None]
        q, u = p * dy, p * dl
        put = lambda v: v.reshape(shape)
        self.t, self.logZ, self.L, self.mu = put(c.t), put(top[:, 0] + np.log(Z)), put(L), put(mu)
        self.V, self.C, self.W = put((q * dy).sum(1)), put((q * dl).sum(1)), put((u * dl).sum(1))
        self.k3, self.k21, self.k12 = put((q * dy * dy).sum(1)), put((q * dy * dl).sum(1)), put((q * dl * dl).sum(1))


def likelihood(t, x, y, step=0.15, full=True):
    """x, y: J by n. Parameters: two coefficients, log nu, log sigma."""
    v = np.arange(-6, 6.001, step)
    nu, s = np.exp(t[2:])
    m = Row((t[0] + t[1] * x)[..., None] + s * v, nu)
    n = y[..., None]
    l = n * m.t - nu * LOGF[y][..., None] - m.logZ
    G = l.sum(1) - v * v / 2 + np.log(step) - 0.5 * np.log(2 * np.pi)
    top = G.max(1, keepdims=True)
    P = np.exp(G - top)
    value = (top + np.log(P.sum(1, keepdims=True))).sum()
    if not full:
        return value
    P /= P.sum(1, keepdims=True)
    a, b, r = m.mu / m.V, m.C / m.V, n - m.mu
    D = r * b - (LOGF[y][..., None] - m.L)
    d1, d2 = r * a, nu * D
    d11, d12 = -m.mu * a + r * a * (1 - a * m.k3 / m.V), -nu * r * a * (b * m.k3 - m.k21) / m.V
    d22 = nu * D + nu**2 * (r * (b * m.k21 - m.k12 - b * (b * m.k3 - m.k21)) / m.V + b * m.C - m.W)
    cols = [np.ones_like(x), x]
    u = s * v
    S = np.stack([d1.sum(1), np.einsum("jn,jnv->jv", x, d1), d2.sum(1), u * d1.sum(1)], -1)
    E = np.einsum("jv,jvp->jp", P, S)
    H = np.einsum("jv,jvp,jvq->pq", P, S, S) - E.T @ E
    w = [(cols[0], 1.0, 0), (cols[1], 1.0, 0), (cols[0], 1.0, 1), (cols[0], u, 0)]
    second = {(0, 0): d11, (0, 1): d12, (1, 0): d12, (1, 1): d22}
    for i in range(4):
        for j in range(4):
            H[i, j] += (P * np.einsum("jn,jnv->jv", w[i][0] * w[j][0], second[w[i][2], w[j][2]]) * w[i][1] * w[j][1]).sum()
    H[3, 3] += E[:, 3].sum()
    return value, E.sum(0), H


def fit(x, y, t):
    v, g, H = likelihood(t, x, y)
    for _ in range(60):
        w, U = np.linalg.eigh(H)
        step = U @ ((U.T @ g) / np.maximum(np.abs(w), 1e-3 * np.abs(w).max()))
        step *= min(1, 0.7 / np.abs(step).max())
        size = 1.0
        while size > 1e-6 and not likelihood(t + size * step, x, y, full=False) >= v - 1e-9:
            size /= 2
        t = t + size * step
        if t[3] < -5 or t[2] < -5 or t[2] > 4:
            return t, H, "sigma" if t[3] < -5 else "nu"
        v, g, H = likelihood(t, x, y)
        if np.abs(g).max() < 1e-6:
            return t, H, "ok" if np.linalg.eigvalsh(H).max() < 0 else "flat"
    return t, H, "stopped"


def one(job):
    seed, nu, J = job
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(J, ROWS))
    m = Row(B[0] + B[1] * x + SD * rng.normal(size=(J, 1)), nu)
    k = np.arange(600)
    p = np.exp(m.t[..., None] * k - nu * LOGF[:600] - m.logZ[..., None])
    y = np.minimum((np.cumsum(p, -1) < rng.random((J, ROWS, 1))).sum(-1), 599)
    truth = np.array([*B, np.log(nu), np.log(SD)])
    t, H, state = fit(x, y, np.array([np.log(y.mean() + 0.1), 0.0, 0.0, np.log(0.4)]))
    if state != "ok":
        return state, None, None, 0.0
    se = np.sqrt(np.diag(np.linalg.inv(-H)))
    gap = abs(likelihood(t, x, y, 0.075, False) - likelihood(t, x, y, full=False)) if seed % 10 == 0 else 0.0
    return "ok", t, np.abs(t - truth) < 1.96 * se, gap


if __name__ == "__main__":
    many = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    with Pool(5) as pool:
        for nu, J in CASES:
            out = pool.map(one, [(100 + i, nu, J) for i in range(many)], chunksize=1)
            good = [o for o in out if o[0] == "ok"]
            t, inside = np.array([o[1] for o in good]), 100 * np.array([o[2] for o in good]).mean(0)
            lost = {k: sum(o[0] == k for o in out) for k in {o[0] for o in out} - {"ok"}}
            print(f"nu {nu}, {J:3d} groups: {len(good)} of {many} fitted {lost or ''} | covered: b0 {inside[0]:.0f}%, b1 {inside[1]:.0f}%, nu {inside[2]:.0f}%, sigma {inside[3]:.0f}%"
                  f" | means: b1 {t[:, 1].mean():.3f}, nu {np.exp(t[:, 2]).mean():.2f}, sigma {np.exp(t[:, 3]).mean():.3f} | grid {max(o[3] for o in good):.0e}", flush=True)
