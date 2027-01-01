"""Reference results from Python for Conway-Maxwell-Poisson counts with random intercepts and slopes (Docs/Maths.md, sections 14 and 17).
Prints key,value pairs.

Every integral is a sum over one fixed, wide and even grid. The distribution is summed term by term for a table of means and dispersions,
and splines of degree 7 give the values between them; the script checks them against sums at other places. Second derivatives and the
derivatives of the averages are differences.
Usage: validate_cmp_groups.py <data folder> [cmp-slopes] [names of models]
"""
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
import numpy as np
import scipy.special as sp
import scipy.stats as st
from scipy.interpolate import BSpline, make_interp_spline

WORKSHOPS = dict(file="workshops.csv", group="workshop", exposure="hours", predictors=["experience", "shift", "trained"], reference={"shift": "Day", "trained": "No"},
                 at={"experience": 5, "shift": "Night", "trained": "Yes"}, amount=2)
KITCHENS = dict(file="kitchens.csv", group="kitchen", exposure="days", predictors=["demand_score", "helper"], reference={"helper": "No"},
                at={"demand_score": 1.2, "helper": "Yes"}, amount=2)
# Data, outcome, variables of the dispersion, places of the random effects among the coefficients, correlated or not, range of log nu.
CASES = {"cmp.workshops.boxes": (WORKSHOPS, "boxes", [], [0], True, (-1, 2)), "cmp.workshops.faults": (WORKSHOPS, "faults", [], [0], True, (-2, 0.8)),
         "hcmp.workshops.boxes": (WORKSHOPS, "boxes", ["experience", "trained"], [0], True, (-1.6, 2.4)),
         "hcmp.workshops.faults": (WORKSHOPS, "faults", ["trained"], [0], True, (-2, 0.8))}
SLOPES = {"cmp.kitchens.meals": (KITCHENS, "meals", [], [0, 1], True, (-0.5, 1.6)), "cmp.kitchens.spills": (KITCHENS, "spills", [], [0, 1], True, (-1.6, 1)),
          "cmp.kitchens.independent": (KITCHENS, "meals", [], [0, 1], False, (-0.5, 1.6)), "cmp.kitchens.slope": (KITCHENS, "spills", [], [1], True, (-1.8, 1)),
          "hcmp.kitchens.meals": (KITCHENS, "meals", ["helper"], [0, 1], True, (-0.5, 1.8)), "cmp.kitchens.three": (KITCHENS, "spills", [], [0, 1, 2], False, (-1.6, 1))}
CRIT = st.norm.ppf(0.975)
LOGS = sp.gammaln(np.arange(60000) + 1.0)
LOW, HIGH = -9.0, 7.0  # beyond these means no point matters


def summed(eta, zeta):
    """log lambda, log Z, V, C and L for means exp(eta) and one log nu: Newton steps in log lambda inside a bracket."""
    mu, nu = np.exp(eta), np.exp(zeta)
    size = int(mu.max() + 16 * np.sqrt(mu.max() / min(1, nu)) + 40 * mu.max() * (nu < 0.5) + 80)
    while True:
        c, f = np.arange(size), LOGS[:size]
        t, low, high = np.where(nu < 1, np.log(mu) - (1 - nu) * np.log1p(mu), nu * np.log(mu + 0.5)), np.full(len(mu), -60.0), np.full(len(mu), 60.0)
        for _ in range(200):
            a = t[:, None] * c - nu * f
            m = a.max(1)
            p = np.exp(a - m[:, None])
            Z = p.sum(1)
            p /= Z[:, None]
            mean = p @ c
            V = p @ (c * c * 1.0) - mean**2
            gap = np.log(mean / mu)
            low, high = np.where(gap < 0, t, low), np.where(gap > 0, t, high)
            with np.errstate(all="ignore"):
                new = t - np.clip(np.nan_to_num(gap * mean / V, nan=0, posinf=1, neginf=-1), -1, 1)
            new = np.where((new <= low) | (new >= high), (low + high) / 2, new)
            if np.abs(gap).max() < 2e-14 or np.abs(new - t).max() < 1e-15:
                break
            t = np.where(np.abs(gap) < 2e-14, t, new)
        if p[:, -1].max() < 1e-17:
            break
        size *= 2
    d = c - mean[:, None]
    L = p @ f
    return np.column_stack([t, m + np.log(Z), (p * d * d).sum(1), (p * d * f).sum(1), L])


class Table:
    """The five functions of `summed` for any mean and dispersion in the range."""

    def __init__(self, zetas, high=HIGH):
        self.range, self.high = zetas, high
        eta = np.arange(LOW, high + 0.01, 0.015)
        zeta = np.arange(zetas[0] - 0.2, zetas[1] + 0.21, 0.03)  # a little wider, as splines are worst at their ends
        # In pieces, as small means need few terms.
        values = np.stack([np.concatenate([summed(eta[i:i + 50], z) for i in range(0, len(eta), 50)]) for z in zeta])
        self.across = make_interp_spline(zeta, values.reshape(len(zeta), -1), 7)
        self.eta = eta
        rng = np.random.default_rng(1)
        for z in rng.uniform(zetas[0], zetas[1], 6):  # between the places of the table
            e = rng.uniform(LOW + 0.1, high - 0.1, 60)
            exact = summed(e, z)
            error = (np.abs(self.at(z)(e) - exact) / np.maximum(1, np.abs(exact))).max()
            assert error < 2e-9, f"the table is off by {error:.1e} at log nu {z:.3f}"
        self.known = {}

    def at(self, zeta):
        return make_interp_spline(self.eta, self.across(zeta).reshape(len(self.eta), 5), 7)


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
    return [(a, b) for a in range(d) for b in range(a + 1) if a == b or correlated]


def mixture(G, others, effects):
    """One effect: an equal mixture of two chi-squares. More: the largest p-value it could be."""
    if effects > 1:
        return st.chi2.sf(G, others + effects)
    return (st.chi2.sf(G, others) if others else 0) / 2 + st.chi2.sf(G, others + 1) / 2


class Data:
    def __init__(self, folder, about, outcome):
        self.about = about
        with open(os.path.join(folder, about["file"])) as f:
            self.table = sorted(csv.DictReader(f), key=lambda r: r[about["group"]])
        self.y = np.array([int(r[outcome]) for r in self.table])
        self.offset = np.log([float(r[about["exposure"]]) for r in self.table])
        self.names = sorted({r[about["group"]] for r in self.table})
        self.group = np.array([self.names.index(r[about["group"]]) for r in self.table])
        self.first = np.searchsorted(self.group, np.arange(len(self.names)))

    def matrix(self, names, rows=None):
        rows, reference = self.table if rows is None else rows, self.about["reference"]
        columns, labels, own = [np.ones(len(rows))], ["Constant"], ["Constant"]
        for name in names:
            for level in sorted({r[name] for r in self.table} - {reference[name]}) if name in reference else [None]:
                columns.append(np.array([float(r[name]) if level is None else float(r[name] == level) for r in rows]))
                labels.append(name if level is None else f"{name}={level}")
                own.append(name)
        return np.column_stack(columns), labels, own


class Model:
    # For each number of random effects: step and reach of the grid for the climbs, and for the results.
    COARSE, FINE = {0: (1, 0), 1: (0.2, 7.5), 2: (0.35, 6.5), 3: (0.5, 6)}, {0: (1, 0), 1: (0.1, 7.5), 2: (0.17, 7.2), 3: (0.25, 7.2)}

    def __init__(self, data, table, X, Z, one, correlated):
        self.D, self.T, self.X, self.Z, self.one, self.d = data, table, X, Z, list(one), len(one)
        self.entries, self.head = entries(self.d, correlated), X.shape[1] + Z.shape[1]
        self.settle(*self.COARSE[self.d])

    def settle(self, step, reach):
        k = np.arange(-int(reach / step), int(reach / step) + 1) * step
        V = np.array(list(product(k, repeat=self.d)), dtype=float).reshape(len(k)**self.d, self.d)
        self.V = V[(V * V).sum(1) <= reach**2 + 1e-9]
        self.W = -(self.V**2).sum(1) / 2 + self.d * (np.log(step) - np.log(2 * np.pi) / 2)

    def factor(self, p):
        L = np.zeros((self.d, self.d))
        for (a, b), v in zip(self.entries, p[self.head:]):
            L[a, b] = np.exp(v) if a == b else v
        return L

    def likelihood(self, p, what="gradient"):
        D, X, Z, k = self.D, self.X, self.Z, self.X.shape[1]
        base, zeta, L = X @ p[:k] + D.offset, Z @ p[k:self.head], self.factor(p)
        failed = (-np.inf, np.zeros(len(p)))
        if zeta.min() < self.T.range[0] or zeta.max() > self.T.range[1] or not np.isfinite(base).all() or np.abs(base).max() > 50 or (L > 5).any():
            return failed[0] if what == "value" else failed
        U, nu, n, J = X[:, self.one], np.exp(zeta), len(D.y), len(D.names)
        loads, l = U @ L, LOGS[D.y]
        kinds = [(np.flatnonzero(zeta == z), self.T.at(z)) for z in np.unique(zeta)]
        top, total = np.full(J, -np.inf), np.zeros(J)
        R1, R2, S = np.zeros(n), np.zeros(n), np.zeros((n, self.d))
        size = max(1, 1_500_000 // n)
        for i in range(0, len(self.V), size):
            V = self.V[i:i + size]
            eta = base[:, None] + loads @ V.T
            inside = np.clip(eta, LOW, self.T.high)
            F = np.empty(eta.shape + (5,))
            for rows, spline in kinds:
                F[rows] = spline(inside[rows])
            # The smallest means are Poisson with almost no counts; the largest have no chance.
            low = eta < LOW
            F[low] = np.column_stack([eta[low], np.exp(eta[low]), np.exp(eta[low]), 0 * eta[low], 0 * eta[low]])
            rows = D.y[:, None] * F[..., 0] - F[..., 1] - (nu * l)[:, None]
            rows[eta > self.T.high] = -1e4
            G = np.add.reduceat(rows, D.first, axis=0) + self.W[i:i + size]
            new = np.maximum(top, G.max(1))
            scale = np.exp(top - new)
            P = np.exp(G - new[:, None])
            total = total * scale + P.sum(1)
            top = new
            if what == "value":
                continue
            by = scale[D.group]
            w = P[D.group]
            r = D.y[:, None] - np.exp(inside)
            d1 = w * r * np.exp(inside) / F[..., 2]
            R1, S = R1 * by + d1.sum(1), S * by[:, None] + d1 @ V
            R2 = R2 * by + (w * (r * F[..., 3] / F[..., 2] - (l[:, None] - F[..., 4]))).sum(1)
        value = (top + np.log(total)).sum()
        if what == "value":
            return value
        if what == "effects":  # E[v] of each group, by the weights of a last pass
            out = np.zeros((J, self.d))
            for i in range(0, len(self.V), size):
                V = self.V[i:i + size]
                inside = np.clip(base[:, None] + loads @ V.T, LOW, HIGH)
                rows = np.empty(inside.shape)
                for own, spline in kinds:
                    f = spline(inside[own])
                    rows[own] = D.y[own][:, None] * f[..., 0] - f[..., 1] - (nu * l)[own][:, None]
                out += np.exp(np.add.reduceat(rows, D.first, axis=0) + self.W[i:i + size] - top[:, None]) @ V
            return out / total[:, None] @ L.T
        many = total[D.group]
        R1, R2, S = R1 / many, nu * R2 / many, S / many[:, None]
        own = [U[:, a] @ S[:, b] * (L[a, a] if a == b else 1) for a, b in self.entries]
        return value, np.concatenate([X.T @ R1, Z.T @ R2, own])

    def climb(self, start):
        """BFGS with halved steps, in variables with mean 0 and standard deviation 1; p = U q."""
        U, first = np.eye(len(start)), 0
        for M in (self.X, self.Z):
            for j in range(1, M.shape[1]):
                U[first + j, first + j], U[first, first + j] = 1 / M[:, j].std(), -M[:, j].mean() / M[:, j].std()
            first += M.shape[1]
        p, B = np.array(start), np.eye(len(start)) / len(self.D.y)
        value, g = self.likelihood(p)
        g = U.T @ g
        for _ in range(200):
            step = B @ g
            step *= min(1, 0.7 / np.abs(step).max())
            t = 1.0
            while True:
                new, h = self.likelihood(p + U @ (t * step))
                if new >= value + 1e-4 * t * (step @ g) or t < 1e-8:
                    break
                t /= 2
            h = U.T @ h
            s, y = t * step, g - h
            p, gain, value, g = p + U @ s, new - value, new, h
            if s @ y > 0:
                rho, I = 1 / (s @ y), np.eye(len(p))
                B = (I - rho * np.outer(s, y)) @ B @ (I - rho * np.outer(y, s)) + rho * np.outer(s, s)
            if np.abs(g).max() < 1e-5 or gain < 1e-12:
                break
        return p, value

    def fit(self, starts):
        """The highest end of the climbs, by Newton steps on the fine grid. The parameters, the value and the Hessian of the coarse grid."""
        self.settle(*self.COARSE[self.d])
        p = max((self.climb(s) for s in starts), key=lambda e: e[1])[0]
        H = slope(lambda x: self.likelihood(x)[1], p)
        self.settle(*self.FINE[self.d])
        for _ in range(12):
            step = np.linalg.solve((H + H.T) / 2, self.likelihood(p)[1])
            p = p - step
            if np.abs(step).max() < 1e-10:
                break
        assert np.abs(step).max() < 1e-8, step
        return p, self.likelihood(p, "value")


def report(job):
    folder, name = job
    about, outcome, second, one, correlated, zetas = (CASES | SLOPES)[name]
    D, table, out = Data(folder, about, outcome), Table(zetas), []
    put = lambda key, value: out.append(f"{name}.{key},{value:.17g}")
    predictors = about["predictors"]
    X, terms, own = D.matrix(predictors)
    Z, zterms, zown = D.matrix(second)
    k, m, n, d = X.shape[1], Z.shape[1], len(D.y), len(one)
    # Without random effects the dispersion is larger, but no mean is.
    ordinary, base = Model(D, Table((zetas[0] - 1, zetas[1]), 4.5), X, Z, [], False).fit([np.r_[np.log(D.y.sum() / np.exp(D.offset).sum()), np.zeros(k - 1 + m)]])
    M = Model(D, table, X, Z, one, correlated)
    if (Z @ ordinary[k:]).min() < zetas[0] + 0.3:  # start inside the table
        ordinary[k:] = np.r_[zetas[0] / 2, np.zeros(m - 1)]
    p, value = M.fit([np.r_[ordinary, [np.log(s) if a == b else 0 for a, b in M.entries]] for s in (0.3, 0.7)])
    H = slope(lambda x: M.likelihood(x)[1], p)
    C = np.linalg.inv(-(H + H.T) / 2)
    se, L = np.sqrt(np.diag(C)), M.factor(p)
    M.settle(M.FINE[d][0] * 0.83, M.FINE[d][1] + 0.4)
    assert abs(M.likelihood(p, "value") - value) < 1e-8, M.likelihood(p, "value") - value
    M.settle(*M.FINE[d])

    def reduced(columns=(), zcolumns=(), gone=()):
        """The maximum without some columns, and without some random effects."""
        keep, zkeep = [j for j in range(k) if j not in columns], [j for j in range(m) if j not in zcolumns]
        i = [a for a, j in enumerate(one) if j not in columns and j not in gone]
        R = Model(D, table, X[:, keep], Z[:, zkeep], [keep.index(one[a]) for a in i], correlated)
        K = np.linalg.cholesky((L @ L.T)[np.ix_(i, i)]) if i else L
        return R.fit([np.r_[p[keep], p[[k + j for j in zkeep]], [np.log(K[a, a]) if a == b else K[a, b] for a, b in R.entries]]])[1]

    def removed(columns):
        """How many random effects go with these columns, and how many entries of their matrix."""
        left = sum(j not in columns for j in one)
        return d - left, len(entries(d, correlated)) - len(entries(left, correlated))

    put("n", n)
    put("loglik", value)
    everything = list(range(1, k))
    null = reduced(everything)
    put("loglik.null", null)
    put("aic", -2 * value + 2 * len(p))
    put("bic", -2 * value + np.log(n) * len(p))
    G, (gone, total) = 2 * (value - null), removed(everything)
    put("overall.stat", G)
    put("overall.p", mixture(G, k - 1 + total - gone, gone) if gone else st.chi2.sf(G, k - 1))
    for j in range(k):
        for key, v in (("coef", p[j]), ("se", se[j]), ("stat", p[j] / se[j]), ("p", 2 * st.norm.sf(abs(p[j] / se[j]))), ("lower", p[j] - CRIT * se[j]), ("upper", p[j] + CRIT * se[j])):
            put(f"{key}[{terms[j]}]", v)
    for j in range(m) if second else []:
        put(f"second.coef[{zterms[j]}]", p[k + j])
        put(f"second.se[{zterms[j]}]", se[k + j])

    def spread(key, f, change, by):
        middle, g = f(p), slope(f, p, 1e-4)
        s = np.sqrt(g @ C @ g)
        for part, v in (("", change(middle)), (".se", s * by(middle)), (".lower", change(middle - CRIT * s)), (".upper", change(middle + CRIT * s))):
            put(f"extra{part}[{key}]", v)
    if not second:
        spread("cmpDispersion", lambda p: p[k], np.exp, np.exp)
    sigma = lambda p: M.factor(p) @ M.factor(p).T
    for a, j in enumerate(one):
        spread("groupDeviation" if j == 0 else f"sd {terms[j]}", lambda p: np.log(sigma(p)[a, a]) / 2, np.exp, np.exp)
        for b in range(a) if correlated else ():
            spread(f"cor {'intercept' if one[b] == 0 else terms[one[b]]};{terms[j]}",
                   lambda p: np.arctanh(sigma(p)[a, b] / np.sqrt(sigma(p)[a, a] * sigma(p)[b, b])), np.tanh, lambda x: 1 - np.tanh(x)**2)
    R = np.corrcoef(X[:, 1:].T)
    for v in predictors:
        columns = [j for j in range(k) if own[j] == v]
        G, (gone, total) = 2 * (value - reduced(columns)), removed(columns)
        put(f"test.stat[{v}]", G)
        put(f"test.p[{v}]", mixture(G, len(columns) + total - gone, gone) if gone else st.chi2.sf(G, len(columns)))
        if gone:
            G = 2 * (value - reduced(gone=columns))
            put(f"slope.stat[{v}]", G)
            put(f"slope.p[{v}]", mixture(G, total - gone, gone))
        i = np.array(columns) - 1
        rest = np.setdiff1d(np.arange(k - 1), i)
        put(f"vif[{v}]", (np.linalg.det(R[np.ix_(i, i)]) * np.linalg.det(R[np.ix_(rest, rest)]) / np.linalg.det(R)) ** (1 / len(i)))
    for v in second:
        columns = [j for j in range(m) if zown[j] == v]
        G = 2 * (value - reduced((), columns))
        put(f"second.test.stat[{v}]", G)
        put(f"second.test.p[{v}]", st.chi2.sf(G, len(columns)))
    G = 2 * (value - base)
    put("extra.stat", G)
    put("extra.p", mixture(G, len(M.entries) - d, d))
    if second:  # the same dispersion in every row
        simpler, df = reduced((), range(1, m)), m - 1
    else:  # Poisson: nu = 1
        def poisson(q, what=None):
            """The value and gradient on the grid of M."""
            K = M.factor(np.r_[q[:k], 0, q[k:]])
            eta = (X @ q[:k] + D.offset)[:, None] + X[:, one] @ K @ M.V.T
            G = np.add.reduceat(D.y[:, None] * eta - np.exp(eta) - LOGS[D.y][:, None], D.first, axis=0) + M.W
            t = G.max(1)
            P = np.exp(G - t[:, None])
            d1 = (P / P.sum(1)[:, None])[D.group] * (D.y[:, None] - np.exp(eta))
            S = d1 @ M.V
            return (t + np.log(P.sum(1))).sum(), np.concatenate([X.T @ d1.sum(1), [X[:, one[a]] @ S[:, b] * (K[a, a] if a == b else 1) for a, b in M.entries]])
        M.settle(*M.COARSE[d])
        q = np.r_[p[:k], p[k + 1:]]
        for _ in range(60):  # Newton with halved steps, close to the start
            H = slope(lambda x: poisson(x)[1], q)
            value_, g = poisson(q)
            e, Q = np.linalg.eigh((H + H.T) / 2)
            step, t = Q @ (Q.T @ g / np.maximum(np.abs(e), 1e-3)), 1.0
            while not poisson(q + t * step)[0] >= value_ - 1e-10 and t > 1e-6:
                t /= 2
            q = q + t * step
            if np.abs(step).max() < 1e-7:
                break
        M.settle(*M.FINE[d])
        for _ in range(8):
            q = q - np.linalg.solve(H, poisson(q)[1])
        simpler, df = poisson(q)[0], 1
        assert np.abs(poisson(q)[1]).max() < 1e-7
    G = 2 * (value - simpler)
    put("intercept.stat[cmpDispersion]", G)
    put("intercept.p[cmpDispersion]", st.chi2.sf(G, df))
    effects, U = M.likelihood(p, "effects"), X[:, one]
    for a, j in enumerate(one):
        if j:
            put(f"slope.positive[{terms[j]}]", st.norm.cdf(p[j] / np.sqrt((L @ L.T)[a, a])))
        for g in range(5):
            put(f"group[{D.names[g]}]" if j == 0 else f"slope.group[{terms[j]};{D.names[g]}]", effects[g, a] + (p[j] if j else 0))
    shares, zeta, wide = np.zeros(4), Z @ p[k:k + m], np.sqrt(((U @ L)**2).sum(1))
    splines = {z: table.at(z) for z in np.unique(zeta)}
    v = np.arange(-7.5, 7.51, 0.1)
    for i in range(n):
        F = splines[zeta[i]](np.clip(X[i] @ p[:k] + D.offset[i] + wide[i] * v, LOW, HIGH))
        for c in range(4):
            shares[c] += np.exp(c * F[:, 0] - F[:, 1] - np.exp(zeta[i]) * LOGS[c]) @ st.norm.pdf(v) * 0.1 / n
    for c in range(4):
        put(f"count.share[{c}]", shares[c])

    mean = lambda p, X, offset: np.exp(X @ p[:k] + offset + ((X[:, one] @ M.factor(p))**2).sum(1) / 2)

    def effect(j):
        A = X.copy()
        if own[j] in about["reference"]:
            A[:, [i for i in range(k) if own[i] == own[j]]] = 0
            B = A.copy()
            B[:, j] = 1
            return lambda p: (mean(p, B, D.offset) - mean(p, A, D.offset)).mean()
        def f(p, h=1e-3):
            def at(by):
                B = A.copy()
                B[:, j] += by
                return mean(p, B, D.offset).mean()
            return (8 * (at(h) - at(-h)) - (at(2 * h) - at(-2 * h))) / (12 * h)
        return f
    for j in range(1, k):
        f = effect(j)
        g = slope(f, p)
        put(f"ame[{terms[j]}]", f(p))
        put(f"ame.se[{terms[j]}]", np.sqrt(g @ C @ g))
    x = D.matrix(predictors, [about["at"]])[0]
    f = lambda p: np.log(mean(p, x, np.log(about["amount"]))[0])
    g = slope(f, p)
    half = CRIT * np.sqrt(g @ C @ g)
    put("predict", np.exp(f(p)))
    put("predict.lower", np.exp(f(p) - half))
    put("predict.upper", np.exp(f(p) + half))
    return "\n".join(out)


if __name__ == "__main__":
    names = [a for a in sys.argv[2:] if a != "cmp-slopes"] or list(SLOPES if "cmp-slopes" in sys.argv else CASES)
    with ProcessPoolExecutor(3) as pool:
        for text in pool.map(report, [(sys.argv[1], name) for name in names]):
            print(text, flush=True)
