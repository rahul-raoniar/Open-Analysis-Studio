"""Reference results from Python for zero-inflated counts with random intercepts (Docs/Maths.md, section 13). Prints key,value pairs.

The integrals are sums over one fixed, wide and even grid. Second derivatives and the derivatives of the averages are differences.
Usage: validate_zero_inflated_groups.py <data folder> [names of models]
"""
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
import numpy as np
import scipy.optimize as so
import scipy.special as sp
import scipy.stats as st

COUNT, ZERO, REFERENCE = ["distance_km", "age", "travel"], ["distance_km", "club"], {"travel": "Walk", "club": "No"}
AT, MONTHS = {"distance_km": 4, "age": 12, "travel": "Bus", "club": "Yes"}, 2
# Name, negative binomial, random intercept of the counts and of the extra zeros, variables of the extra zeros.
CASES = [(f"{model}.schools.{part}", model == "zinb", on, ZERO) for model in ("zip", "zinb")
         for part, on in (("count", (1, 0)), ("zeros", (0, 1)), ("both", (1, 1)))] + [("zip.schools.plain", False, (1, 0), [])]
CRIT = st.norm.ppf(0.975)


def slope(f, p):
    """Derivatives of f by differences with four points; one row for each parameter."""
    out = []
    for k in range(len(p)):
        h = 1e-3 * max(1, abs(p[k]))
        e = np.zeros(len(p))
        e[k] = h
        out.append((8 * (f(p + e) - f(p - e)) - (f(p + 2 * e) - f(p - 2 * e))) / (12 * h))
    return np.array(out)


def grid(on, step):
    v = np.arange(-9, 9 + step / 2, step) if on else np.zeros(1)
    return v, st.norm.logpdf(v) + np.log(step) if on else np.zeros(1)


class Model:
    def __init__(self, folder):
        with open(os.path.join(folder, "schools.csv")) as f:
            self.table = list(csv.DictReader(f))
        self.table.sort(key=lambda r: r["school"])
        self.y = np.array([int(r["days_absent"]) for r in self.table])
        self.offset = np.log([float(r["months"]) for r in self.table])
        self.names, self.group = np.unique([r["school"] for r in self.table], return_inverse=True)
        self.n, self.J, self.zero = len(self.y), len(self.names), self.y == 0

    def matrix(self, variables, rows=None):
        rows = self.table if rows is None else rows
        columns, terms, own = [np.ones(len(rows))], ["Constant"], []
        for v in variables:
            values = [r[v] for r in rows]
            for level in sorted({r[v] for r in self.table} - {REFERENCE[v]}) if v in REFERENCE else [None]:
                columns.append(np.array([float(x) if level is None else float(x == level) for x in values]))
                terms.append(v if level is None else f"{v}={level}")
                own.append(v)
        return np.column_stack(columns), terms, [None] + own

    def add(self, values, mask):
        out = np.zeros((self.J,) + values.shape[1:])
        np.add.at(out, self.group[mask], values)
        return out

    def likelihood(self, p, X, Z, nb, on, want="gradient", steps=(0.05, 0.1)):
        k, m, q, step = X.shape[1], Z.shape[1], int(nb), steps[on[0] and on[1]]
        s = np.exp(p[k + m + q:])
        (a, wa), (b, wb) = grid(on[0], step), grid(on[1], step)
        u, t = (s[0] if on[0] else 0) * a, (s[-1] if on[1] else 0) * b
        eta, zeta = (X @ p[:k] + self.offset)[:, None] + u, (Z @ p[k:k + m])[:, None] + t
        mu, y = np.exp(np.minimum(eta, 600)), self.y[:, None]
        if nb:
            alpha = np.exp(p[k + m])
            size = 1 / alpha
            count = sp.gammaln(y + size) - sp.gammaln(size) - sp.gammaln(y + 1) + y * (p[k + m] + eta) - (y + size) * np.log1p(alpha * mu)
            d1 = (y - mu) / (1 + alpha * mu)
            d3 = -size * (sp.digamma(y + size) - sp.digamma(size) - np.log1p(alpha * mu) - (y - mu) * alpha / (1 + alpha * mu))
        else:
            count, d1, d3 = y * eta - mu - sp.gammaln(y + 1), y - mu, np.zeros_like(mu)
        none = -np.logaddexp(0, zeta)
        z, o = self.zero, ~self.zero
        mixed = np.logaddexp(zeta[z][:, None, :], count[z][:, :, None])
        G = self.add(mixed, z) + self.add(none, slice(None))[:, None, :] + self.add(count[o], o)[:, :, None] + wa[:, None] + wb
        flat = G.reshape(self.J, -1)
        total = sp.logsumexp(flat, axis=1)
        if want == "value":
            return total.sum()
        W = np.exp(G - total[:, None, None])
        A, B = W.sum(2), W.sum(1)
        if want == "effects":
            return A @ u, B @ t
        Q = np.exp(count[z][:, :, None] - mixed)
        QA, RB = (Q * W[self.group[z]]).sum(2), ((1 - Q) * W[self.group[z]]).sum(1)
        first, second = np.empty_like(d1), -sp.expit(zeta) * B[self.group]
        first[z], first[o] = QA, A[self.group[o]]
        third = first * d3
        first = first * d1
        second[z] += RB
        g = [X.T @ first.sum(1), Z.T @ second.sum(1)] + ([[third.sum()]] if nb else []) + ([[(first * u).sum()]] if on[0] else []) + ([[(second * t).sum()]] if on[1] else [])
        return total.sum(), np.concatenate(g)

    def fit(self, X, Z, nb, on, starts):
        best = None
        for start in starts:
            f = lambda p: tuple(-v for v in self.likelihood(p, X, Z, nb, on))
            p = so.minimize(f, start, jac=True, method="BFGS", options=dict(gtol=1e-4)).x
            if np.any(np.abs(p) > 20):
                continue
            for _ in range(20):
                g = self.likelihood(p, X, Z, nb, on)[1]
                H = slope(lambda x: self.likelihood(x, X, Z, nb, on)[1], p)
                change = np.linalg.solve(H, g)
                p = p - change
                if np.abs(change).max() < 1e-9:
                    break
            assert np.linalg.eigvalsh((H + H.T) / 2).max() < 0
            value = self.likelihood(p, X, Z, nb, on, "value")
            if best is None or value > best[1]:
                best = p, value
        return best

    def averages(self, zeta, sigma):
        if sigma == 0:
            return sp.expit(zeta)
        v, w = grid(True, 0.02)
        return sp.expit(np.asarray(zeta)[..., None] + sigma * v) @ np.exp(w)


def report(job):
    folder, name = job
    _, nb, on, zero = next(c for c in CASES if c[0] == name)
    M, out = Model(folder), []
    put = lambda key, value: out.append(f"{name}.{key},{value:.17g}")
    X, terms, own = M.matrix(COUNT)
    Z, zterms, zown = M.matrix(zero)
    k, m, q, d, n = len(terms), len(zterms), int(nb), sum(on), M.n
    start = np.r_[np.log(M.y.sum() / np.exp(M.offset).sum()) + 0.5, np.zeros(k - 1), -1, np.zeros(m - 1), [-1] * q]
    ordinary, base = M.fit(X, Z, nb, (0, 0), [start])
    p, value = M.fit(X, Z, nb, on, [np.r_[ordinary, [np.log(s)] * d] for s in (0.5, 1.2)])
    assert abs(M.likelihood(p, X, Z, nb, on, "value", (0.03, 0.08)) - value) < 1e-9
    V = np.linalg.inv(-slope(lambda x: M.likelihood(x, X, Z, nb, on)[1], p))
    V, se = (V + V.T) / 2, np.sqrt(np.diag(V))

    def without(columns, zcolumns=()):
        keep, zkeep = [j for j in range(k) if j not in columns], [j for j in range(m) if j not in zcolumns]
        kept = keep + [k + j for j in zkeep] + list(range(k + m, len(p)))
        return M.fit(X[:, keep], Z[:, zkeep], nb, on, [p[kept]])[1]

    put("n", n)
    put("loglik", value)
    null = without(range(1, k))
    put("loglik.null", null)
    put("aic", -2 * value + 2 * len(p))
    put("bic", -2 * value + np.log(n) * len(p))
    put("overall.stat", 2 * (value - null))
    put("overall.p", st.chi2.sf(2 * (value - null), k - 1))
    for j, term in enumerate(terms):
        z = p[j] / se[j]
        for key, v in (("coef", p[j]), ("se", se[j]), ("stat", z), ("p", 2 * st.norm.sf(abs(z))), ("lower", p[j] - CRIT * se[j]), ("upper", p[j] + CRIT * se[j])):
            put(f"{key}[{term}]", v)
    for j, term in enumerate(zterms):
        put(f"second.coef[{term}]", p[k + j])
        put(f"second.se[{term}]", se[k + j])
    kinds = (["overdispersion"] if nb else []) + (["groupDeviation"] if on[0] else []) + (["extraZeroDeviation"] if on[1] else [])
    for kind, v, s in zip(kinds, p[k + m:], se[k + m:]):
        for key, x in (("", np.exp(v)), (".se", np.exp(v) * s), (".lower", np.exp(v - CRIT * s)), (".upper", np.exp(v + CRIT * s))):
            put(f"extra{key}[{kind}]", x)
    for v in dict.fromkeys(own[1:]):
        columns = [j for j in range(k) if own[j] == v]
        D = 2 * (value - without(columns))
        put(f"test.stat[{v}]", D)
        put(f"test.p[{v}]", st.chi2.sf(D, len(columns)))
        R = np.corrcoef(X[:, 1:].T)
        i = np.array(columns) - 1
        rest = np.setdiff1d(np.arange(k - 1), i)
        put(f"vif[{v}]", (np.linalg.det(R[np.ix_(i, i)]) * np.linalg.det(R[np.ix_(rest, rest)]) / np.linalg.det(R)) ** (1 / len(i)))
    for v in dict.fromkeys(zown[1:]):
        columns = [j for j in range(m) if zown[j] == v]
        D = 2 * (value - without([], columns))
        put(f"second.test.stat[{v}]", D)
        put(f"second.test.p[{v}]", st.chi2.sf(D, len(columns)))
    D = 2 * (value - base)
    put("extra.stat", D)
    put("extra.p", st.chi2.sf(D, 1) / 2 if d == 1 else st.chi2.sf(D, 2))
    if d == 2:
        for kind, other, keep in (("groupDeviation", (0, 1), -1), ("extraZeroDeviation", (1, 0), -2)):
            D = 2 * (value - M.fit(X, Z, nb, other, [np.r_[p[:-2], p[keep]]])[1])
            put(f"intercept.stat[{kind}]", D)
            put(f"intercept.p[{kind}]", st.chi2.sf(D, 1) / 2)
    for key, values, there in zip(("group", "group.zeros"), M.likelihood(p, X, Z, nb, on, "effects"), on):
        for j in range(5 if there else 0):
            put(f"{key}[{M.names[j]}]", values[j])

    def deviations(p):
        s = np.exp(p[k + m + q:])
        return s[0] if on[0] else 0.0, s[-1] if on[1] else 0.0

    def mean(p, X, Z, offset):
        a, b = deviations(p)
        return np.exp(X @ p[:k] + offset + a * a / 2) * (1 - M.averages(Z @ p[k:k + m], b))
    share = M.averages(Z @ p[k:k + m], deviations(p)[1])
    put("extra.zeros", share.mean())
    v, w = grid(True, 0.02)
    mu = np.exp((X @ p[:k] + M.offset)[:, None] + deviations(p)[0] * v)
    for c in range(4):
        f = st.nbinom.pmf(c, np.exp(-p[k + m]), 1 / (1 + np.exp(p[k + m]) * mu)) if nb else st.poisson.pmf(c, mu)
        put(f"count.share[{c}]", (share * (c == 0) + (1 - share) * (f @ np.exp(w))).mean())

    def effect(term, v):
        if v not in REFERENCE:
            def f(p, h=1e-3):
                def moved(by):
                    A, B = X.copy(), Z.copy()
                    A[:, [j for j in range(k) if own[j] == v]] += by
                    B[:, [j for j in range(m) if zown[j] == v]] += by
                    return mean(p, A, B, M.offset).mean()
                return (8 * (moved(h) - moved(-h)) - (moved(2 * h) - moved(-2 * h))) / (12 * h)
            return f
        A, B = X.copy(), Z.copy()
        A[:, [j for j in range(k) if own[j] == v]] = 0
        B[:, [j for j in range(m) if zown[j] == v]] = 0
        C, D = A.copy(), B.copy()
        C[:, [j for j in range(k) if terms[j] == term]] = 1
        D[:, [j for j in range(m) if zterms[j] == term]] = 1
        return lambda p: (mean(p, C, D, M.offset) - mean(p, A, B, M.offset)).mean()
    for term, v in dict(zip(terms[1:] + zterms[1:], own[1:] + zown[1:])).items():
        f = effect(term, v)
        g = slope(f, p)
        put(f"ame[{term}]", f(p))
        put(f"ame.se[{term}]", np.sqrt(g @ V @ g))
    x, z = M.matrix(COUNT, [AT])[0], M.matrix(zero, [AT])[0]
    f = lambda p: np.log(mean(p, x, z, np.log(MONTHS))[0])
    g = slope(f, p)
    half = CRIT * np.sqrt(g @ V @ g)
    put("predict", np.exp(f(p)))
    put("predict.lower", np.exp(f(p) - half))
    put("predict.upper", np.exp(f(p) + half))
    return "\n".join(out)


if __name__ == "__main__":
    names = sys.argv[2:] or [c[0] for c in CASES]
    with ProcessPoolExecutor(4) as pool:
        for text in pool.map(report, [(sys.argv[1], name) for name in names]):
            print(text, flush=True)
