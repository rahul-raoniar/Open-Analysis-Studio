"""Reference results from Python for zero-inflated counts with random slopes (Docs/Maths.md, section 15). Prints key,value pairs.

The integral over the random effects of a group is an even grid around their mean given its data, shaped by their covariance, inside
a ball. The app divides space into boxes instead. Second derivatives and the derivatives of the averages are differences.
Usage: validate_zero_inflated_slopes.py <data folder> [names of models]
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

COUNT, ZERO, REFERENCE = ["age_score", "plan"], ["distance_score"], {"plan": "Basic"}
AT, MONTHS = {"age_score": 0.5, "distance_score": 1, "plan": "Plus"}, 2
# Negative binomial, random effects of the counts and of the extra zeros (0 is the intercept), correlated within a part.
CASES = {
    "zip.clinics.count": (False, (0, 1), (), True),
    "zinb.clinics.count": (True, (0, 1), (), True),
    "zip.clinics.zeros": (False, (), (0, 1), True),
    "zinb.clinics.zeros": (True, (), (0, 1), True),
    "zip.clinics.each": (False, (1,), (1,), True),
    "zip.clinics.independent": (False, (0, 1), (), False),
    "zip.clinics.three": (False, (0,), (0, 1), True),
    "zinb.clinics.three": (True, (0, 1), (0,), True),
}
CRIT = st.norm.ppf(0.975)


def slope(f, p, size=1e-3):
    """Derivatives of f by differences with four points; one row for each parameter."""
    out = []
    for k in range(len(p)):
        h = size * max(1, abs(p[k]))
        e = np.zeros(len(p))
        e[k] = h
        out.append((8 * (f(p + e) - f(p - e)) - (f(p + 2 * e) - f(p - 2 * e))) / (12 * h))
    return np.array(out)


def entries(d, correlated):
    return [(i, j) for i in range(d) for j in range(i + 1) if i == j or correlated]


def factor(d, correlated, values):
    L = np.zeros((d, d))
    for (i, j), v in zip(entries(d, correlated), values):
        L[i, j] = np.exp(v) if i == j else v
    return L


class Data:
    def __init__(self, folder):
        with open(os.path.join(folder, "clinic_visits.csv")) as f:
            self.table = list(csv.DictReader(f))
        self.table.sort(key=lambda r: r["clinic"])
        self.y = np.array([int(r["visits"]) for r in self.table])
        self.offset = np.log([float(r["months"]) for r in self.table])
        self.names, self.group = np.unique([r["clinic"] for r in self.table], return_inverse=True)
        self.start = np.nonzero(np.diff(self.group, prepend=-1))[0]
        self.n, self.J, self.zero = len(self.y), len(self.names), self.y == 0

    def matrix(self, variables, rows=None):
        rows = self.table if rows is None else rows
        columns, terms, own = [np.ones(len(rows))], ["Constant"], [None]
        for v in variables:
            for level in sorted({r[v] for r in self.table} - {REFERENCE[v]}) if v in REFERENCE else [None]:
                columns.append(np.array([float(r[v]) if level is None else float(r[v] == level) for r in rows]))
                terms.append(v if level is None else f"{v}={level}")
                own.append(v)
        return np.column_stack(columns), terms, own


class Model:
    """One model: matrices X and Z, and the columns of each that have random effects."""

    def __init__(self, data, X, Z, nb, inX, inZ, correlated):
        self.D, self.X, self.Z, self.nb, self.inX, self.inZ, self.correlated = data, X, Z, nb, list(inX), list(inZ), correlated
        self.a, self.b = len(self.inX), len(self.inZ)
        self.d = self.a + self.b
        self.head = X.shape[1] + Z.shape[1] + nb
        self.U, self.W = X[:, self.inX], Z[:, self.inZ]
        self.one, self.two = entries(self.a, correlated), entries(self.b, correlated)
        self.V = None

    def factors(self, p):
        r = p[self.head:]
        return factor(self.a, self.correlated, r[:len(self.one)]), factor(self.b, self.correlated, r[len(self.one):])

    def place(self, middle, K, step, reach):
        if self.d == 0:
            self.V, self.w = np.zeros((self.D.J, 1, 0)), np.zeros((self.D.J, 1))
            return
        axis = np.arange(-np.ceil(reach / step), np.ceil(reach / step) + 1) * step
        points = np.stack(np.meshgrid(*[axis] * self.d, indexing="ij"), -1).reshape(-1, self.d)
        points = points[(points**2).sum(1) <= reach**2]
        self.V = middle[:, None] + np.einsum("jab,pb->jpa", K, points)
        self.w = (self.d * np.log(step / np.sqrt(2 * np.pi)) + np.linalg.slogdet(K)[1])[:, None] - (self.V**2).sum(2) / 2

    def settle(self, p, rounds, step, reach):
        if self.d == 0:
            return self.place(None, None, step, reach)
        if self.V is None:
            self.place(np.zeros((self.D.J, self.d)), np.repeat(np.eye(self.d)[None], self.D.J, 0), 0.45, 5)
        for _ in range(rounds):
            P = self.likelihood(p, "weights")
            mean = np.einsum("jp,jpa->ja", P, self.V)
            E = self.V - mean[:, None]
            cov = np.einsum("jp,jpa,jpb->jab", P, E, E) + 1e-6 * np.eye(self.d)
            self.place(mean, np.linalg.cholesky(cov), step, reach)

    def likelihood(self, p, want="gradient"):
        D, k, m = self.D, self.X.shape[1], self.Z.shape[1]
        A, B = self.factors(p)
        V1, V2 = self.V[..., :self.a], self.V[..., self.a:]
        eta, zeta = (self.X @ p[:k] + D.offset)[:, None], (self.Z @ p[k:k + m])[:, None]
        if self.a:
            eta = eta + np.einsum("ia,ipa->ip", self.U @ A, V1[D.group])
        if self.b:
            zeta = zeta + np.einsum("ia,ipa->ip", self.W @ B, V2[D.group])
        eta, zeta = np.broadcast_arrays(eta, zeta) if self.d else (eta, zeta)
        y, mu = D.y[:, None], np.exp(np.minimum(eta, 600))
        if self.nb:
            alpha = np.exp(p[k + m])
            size = 1 / alpha
            log1 = np.log1p(alpha * mu)
            count = sp.gammaln(y + size) - sp.gammaln(size) - sp.gammaln(y + 1) + y * (p[k + m] + eta) - (y + size) * log1
        else:
            count = y * eta - mu - sp.gammaln(y + 1)
        l, z = count - np.logaddexp(0, zeta), D.zero
        mixed = np.logaddexp(zeta[z], count[z])
        l[z] += mixed - count[z]
        G = np.add.reduceat(l, D.start) + self.w
        total = sp.logsumexp(G, axis=1)
        if want == "value":
            return total.sum()
        P = np.exp(G - total[:, None])
        if want == "weights":
            return P
        if want == "effects":
            mean = np.einsum("jp,jpa->ja", P, self.V)
            return mean[:, :self.a] @ A.T, mean[:, self.a:] @ B.T
        P = P[D.group]
        first, second = P.copy(), -sp.expit(zeta) * P
        share = np.exp(count[z] - mixed)
        first[z] *= share
        second[z] += (1 - share) * P[z]
        g = []
        if self.nb:
            g = [[(first * -size * (sp.digamma(y + size) - sp.digamma(size) - log1 - (y - mu) * alpha / (1 + alpha * mu))).sum()]]
            first = first * (y - mu) / (1 + alpha * mu)
        else:
            first = first * (y - mu)
        g = [self.X.T @ first.sum(1), self.Z.T @ second.sum(1)] + g
        for part, V, U, L, e in ((first, V1, self.U, A, self.one), (second, V2, self.W, B, self.two)):
            if e:
                S = U.T @ np.einsum("ip,ipa->ia", part, V[D.group])
                g.append([S[i, j] * (L[i, i] if i == j else 1) for i, j in e])
        return total.sum(), np.concatenate(g)

    def climb(self, p):
        for _ in range(12):
            self.settle(p, 2, 0.8, 5.5)
            found = so.minimize(lambda x: tuple(-v / self.D.n for v in self.likelihood(x)), p, jac=True, method="BFGS", options=dict(gtol=1e-7, maxiter=300))
            done = np.abs(found.x - p).max() < 1e-4
            p = found.x
            if done or np.abs(p).max() > 15:
                break
        return p

    # A few clinics have long tails, so the reach matters more than the step.
    FINE = {0: (1, 1), 1: (0.35, 14), 2: (0.42, 14), 3: (0.62, 11)}

    def fit(self, starts, is_full=True):
        """The highest of the climbs, then Newton steps on a fine grid. Models that are only compared need their value alone, in
        which an error of the parameters counts by its square."""
        best = None
        for start in starts:
            p = self.climb(np.asarray(start, float))
            if np.abs(p).max() < 15:
                self.settle(p, 2, *self.FINE[self.d])
                value = self.likelihood(p, "value")
                if best is None or value > best[1] + 1e-6:
                    best = p, value
        if not is_full:
            self.settle(best[0], 2, *self.FINE[self.d])
            p = so.minimize(lambda x: tuple(-v / self.D.n for v in self.likelihood(x)), best[0], jac=True, method="BFGS", options=dict(gtol=1e-6)).x
            return p, self.likelihood(p, "value")
        p, H, last = best[0], None, np.inf
        self.settle(p, 2, *self.FINE[self.d])
        for _ in range(30):
            g = self.likelihood(p)[1]
            if H is None:
                H = slope(lambda x: self.likelihood(x)[1], p)
                H = (H + H.T) / 2
            change = np.linalg.solve(H, g)
            p = p - change
            size = np.abs(change).max()
            if size < 1e-10:
                break
            if size > last / 3:
                H = None
            last = size
        assert H is None or np.linalg.eigvalsh(H).max() < 0
        return p, self.likelihood(p, "value")


def averaged(zeta, sigma):
    v = np.arange(-9, 9.001, 0.02)
    return sp.expit(np.asarray(zeta)[..., None] + np.asarray(sigma)[..., None] * v) @ (st.norm.pdf(v) * 0.02)


def mixture(statistic, others, effects):
    """The p-value when `effects` standard deviations and `others` other parameters are removed."""
    if effects == 1:
        return ((st.chi2.sf(statistic, others) if others else 0) + st.chi2.sf(statistic, others + 1)) / 2
    return st.chi2.sf(statistic, others + effects)


def report(job):
    folder, name = job
    nb, one, two, correlated = CASES[name]
    D, out = Data(folder), []
    put = lambda key, value: out.append(f"{name}.{key},{value:.17g}")
    X, terms, own = D.matrix(COUNT)
    Z, zterms, zown = D.matrix(ZERO)
    k, m, q, n = len(terms), len(zterms), int(nb), D.n
    plain = Model(D, X, Z, nb, (), (), True)
    start = np.r_[np.log(D.y.sum() / np.exp(D.offset).sum()) + 0.5, np.zeros(k - 1), -1, np.zeros(m - 1), [-1] * q]
    ordinary, base = plain.fit([start])
    M = Model(D, X, Z, nb, one, two, correlated)
    sizes = lambda s: [np.log(s) if i == j else 0.0 for i, j in M.one] + [np.log(s) if i == j else 0.0 for i, j in M.two]
    p, value = M.fit([np.r_[ordinary, sizes(s)] for s in (0.5, 1.0)])
    V = np.linalg.inv(-slope(lambda x: M.likelihood(x)[1], p))
    V, se = (V + V.T) / 2, np.sqrt(np.diag(V))
    # The same likelihood on a wider and finer grid.
    step, reach = M.FINE[M.d]
    M.settle(p, 1, step * 0.85, reach + 0.7)
    assert abs(M.likelihood(p, "value") - value) < 1e-8, M.likelihood(p, "value") - value
    M.settle(p, 1, step, reach)
    spreads = M.factors(p)

    def reduced(columns=(), zcolumns=(), gone=(), zgone=(), correlations=correlated):
        """The maximum without some columns, and without some random effects."""
        keep, zkeep = [j for j in range(k) if j not in columns], [j for j in range(m) if j not in zcolumns]
        inX, inZ = [j for j in one if j not in columns and j not in gone], [j for j in two if j not in zcolumns and j not in zgone]
        R = Model(D, X[:, keep], Z[:, zkeep], nb, [keep.index(j) for j in inX], [zkeep.index(j) for j in inZ], correlations)
        r = []
        for all_, kept, L in ((one, inX, spreads[0]), (two, inZ, spreads[1])):
            i = [all_.index(j) for j in kept]
            if i:
                L = np.linalg.cholesky((L @ L.T)[np.ix_(i, i)])
                r += [np.log(L[a, b]) if a == b else L[a, b] for a, b in entries(len(i), correlations)]
        return R.fit([np.r_[p[keep], p[[k + j for j in zkeep]], p[k + m:k + m + q], r]], False)[1]

    removed = lambda inside, columns: (sum(j in columns for j in inside), len(entries(len(inside), correlated)) - len(entries(sum(j not in columns for j in inside), correlated)))

    put("n", n)
    put("loglik", value)
    everything = list(range(1, k))
    null = reduced(everything)
    put("loglik.null", null)
    put("aic", -2 * value + 2 * len(p))
    put("bic", -2 * value + np.log(n) * len(p))
    gone, total = removed(one, everything)
    put("overall.stat", 2 * (value - null))
    put("overall.p", mixture(2 * (value - null), k - 1 + total - gone, gone) if gone else st.chi2.sf(2 * (value - null), k - 1))
    for j, term in enumerate(terms):
        z = p[j] / se[j]
        for key, v in (("coef", p[j]), ("se", se[j]), ("stat", z), ("p", 2 * st.norm.sf(abs(z))), ("lower", p[j] - CRIT * se[j]), ("upper", p[j] + CRIT * se[j])):
            put(f"{key}[{term}]", v)
    for j, term in enumerate(zterms):
        put(f"second.coef[{term}]", p[k + j])
        put(f"second.se[{term}]", se[k + j])

    delta = lambda f: (lambda g: np.sqrt(g @ V @ g))(slope(f, p, 1e-4))

    def spread(key, f, change, by):
        middle, s = f(p), delta(f)
        for part, v in (("", change(middle)), (".se", s * by(middle)), (".lower", change(middle - CRIT * s)), (".upper", change(middle + CRIT * s))):
            put(f"extra{part}[{key}]", v)
    if nb:
        spread("overdispersion", lambda p: p[k + m], np.exp, np.exp)
    for part, (inside, names, kind) in enumerate(((one, terms, "groupDeviation"), (two, zterms, "extraZeroDeviation"))):
        prefix = "zeros " if part else ""
        sigma = lambda p, part=part: (lambda L: L @ L.T)(M.factors(p)[part])
        for a, j in enumerate(inside):
            spread(kind if j == 0 else f"{prefix}sd {names[j]}", lambda p: np.log(sigma(p)[a, a]) / 2, np.exp, np.exp)
            for b in range(a) if correlated else ():
                spread(f"{prefix}cor {'intercept' if inside[b] == 0 else names[inside[b]]};{names[j]}",
                       lambda p: np.arctanh(sigma(p)[a, b] / np.sqrt(sigma(p)[a, a] * sigma(p)[b, b])), np.tanh, lambda x: 1 - np.tanh(x)**2)
    R = np.corrcoef(X[:, 1:].T)
    for part, (names, inside, count, key) in enumerate(((own, one, k, ""), (zown, two, m, "second."))):
        for v in dict.fromkeys(names[1:]):
            columns = [j for j in range(count) if names[j] == v]
            G = 2 * (value - (reduced([], columns) if part else reduced(columns)))
            gone, total = removed(inside, columns)
            put(f"{key}test.stat[{v}]", G)
            put(f"{key}test.p[{v}]", mixture(G, len(columns) + total - gone, gone) if gone else st.chi2.sf(G, len(columns)))
            if gone:
                G = 2 * (value - (reduced(zgone=columns) if part else reduced(gone=columns)))
                put(f"{'zeros.' if part else ''}slope.stat[{v}]", G)
                put(f"{'zeros.' if part else ''}slope.p[{v}]", mixture(G, total - gone, gone))
            if not part:
                i = np.array(columns) - 1
                rest = np.setdiff1d(np.arange(k - 1), i)
                put(f"vif[{v}]", (np.linalg.det(R[np.ix_(i, i)]) * np.linalg.det(R[np.ix_(rest, rest)]) / np.linalg.det(R)) ** (1 / len(i)))
    G = 2 * (value - base)
    put("extra.stat", G)
    put("extra.p", mixture(G, len(p) - M.head - M.d, M.d))
    if one and two:
        for inside, kind, gone in ((one, "groupDeviation", dict(gone=[0])), (two, "extraZeroDeviation", dict(zgone=[0]))):
            if list(inside) == [0]:
                G = 2 * (value - reduced(**gone))
                put(f"intercept.stat[{kind}]", G)
                put(f"intercept.p[{kind}]", mixture(G, 0, 1))
    for part, (effects, inside, names, first) in enumerate(zip(M.likelihood(p, "effects"), (one, two), (terms, zterms), (0, k))):
        for a, j in enumerate(inside):
            if j:
                s = np.sqrt((spreads[part] @ spreads[part].T)[a, a])
                put(f"{'zeros.' if part else ''}slope.positive[{names[j]}]", st.norm.cdf(p[first + j] / s))
            for g in range(5):
                put(f"group{'.zeros' if part else ''}[{D.names[g]}]" if j == 0 else f"{'zeros.' if part else ''}slope.group[{names[j]};{D.names[g]}]",
                    effects[g, a] + (p[first + j] if j else 0))

    def mean(p, X, Z, offset):
        A, B = M.factors(p)
        a, b = ((X[:, list(one)] @ A)**2).sum(1), np.sqrt(((Z[:, list(two)] @ B)**2).sum(1))
        return np.exp(X @ p[:k] + offset + a / 2) * (1 - averaged(Z @ p[k:k + m], b))
    A, B = spreads
    share = averaged(Z @ p[k:k + m], np.sqrt(((Z[:, list(two)] @ B)**2).sum(1)))
    put("extra.zeros", share.mean())
    v = np.arange(-9, 9.001, 0.02)
    mu = np.exp((X @ p[:k] + D.offset)[:, None] + np.sqrt(((X[:, list(one)] @ A)**2).sum(1))[:, None] * v)
    for c in range(4):
        f = st.nbinom.pmf(c, np.exp(-p[k + m]), 1 / (1 + np.exp(p[k + m]) * mu)) if nb else st.poisson.pmf(c, mu)
        put(f"count.share[{c}]", (share * (c == 0) + (1 - share) * (f @ (st.norm.pdf(v) * 0.02))).mean())

    def effect(term, v):
        def set_(value, by=0.0):
            A, B = X.copy(), Z.copy()
            for matrix, names, labels in ((A, own, terms), (B, zown, zterms)):
                for j in range(1, len(names)):
                    if names[j] == v:
                        matrix[:, j] = matrix[:, j] + by if value is None else float(labels[j] == value)
            return A, B
        if v in REFERENCE:
            high, low = set_(term), set_("")
            return lambda p: (mean(p, *high, D.offset) - mean(p, *low, D.offset)).mean()
        h = 1e-3
        moved = [(w, set_(None, by)) for w, by in ((8, h), (-8, -h), (-1, 2 * h), (1, -2 * h))]
        return lambda p: sum(w * mean(p, *at, D.offset).mean() for w, at in moved) / (12 * h)
    for term, v in dict(zip(terms[1:] + zterms[1:], own[1:] + zown[1:])).items():
        f = effect(term, v)
        put(f"ame[{term}]", f(p))
        put(f"ame.se[{term}]", (lambda g: np.sqrt(g @ V @ g))(slope(f, p)))
    x, z = D.matrix(COUNT, [AT])[0], D.matrix(ZERO, [AT])[0]
    f = lambda p: np.log(mean(p, x, z, np.log(MONTHS))[0])
    half = CRIT * (lambda g: np.sqrt(g @ V @ g))(slope(f, p))
    put("predict", np.exp(f(p)))
    put("predict.lower", np.exp(f(p) - half))
    put("predict.upper", np.exp(f(p) + half))
    return "\n".join(out)


if __name__ == "__main__":
    names = sys.argv[2:] or list(CASES)
    with ProcessPoolExecutor(3) as pool:
        for text in pool.map(report, [(sys.argv[1], name) for name in names]):
            print(text, flush=True)
