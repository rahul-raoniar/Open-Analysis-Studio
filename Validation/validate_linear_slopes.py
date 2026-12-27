"""Reference results from Python for linear regression with random slopes (Docs/Maths.md, section 4). Prints key,value pairs.

The likelihood is written from the covariance matrix of each route's rows. Its gradient comes from complex steps, which
have no rounding error, and SciPy finds the maxima. No mixed-model package is used.
Usage: validate_linear_slopes.py <data folder>
"""
import csv
import os
import sys

import numpy as np
import scipy.optimize
import scipy.stats as st

CRIT = st.norm.ppf(0.975)
VARIABLES, REFERENCES = ["traffic_thousands", "curvature", "surface", "median"], {"surface": "Good", "median": "No"}
AT = {"traffic_thousands": 12, "curvature": 3, "surface": "Poor", "median": "Yes"}

with open(os.path.join(sys.argv[1], "routes.csv")) as f:
    table = [r for r in csv.DictReader(f) if "NA" not in r.values()]
names, group = np.unique([r["route"] for r in table], return_inverse=True)
members = [np.flatnonzero(group == g) for g in range(len(names))]
y, n = np.array([float(r["clearance_min"]) for r in table]), len(table)
columns, labels, blocks, at = [np.ones(n)], ["Constant"], {}, [1.0]
for v in VARIABLES:
    values, blocks[v] = [r[v] for r in table], []
    for level in sorted(set(values) - {REFERENCES[v]}) if v in REFERENCES else [None]:
        blocks[v].append(len(columns))
        columns.append(np.array([float(a) if level is None else float(a == level) for a in values]))
        labels.append(v if level is None else f"{v}={level}")
        at.append(float(AT[v]) if level is None else float(AT[v] == level))
# The search may try enormous variances, whose likelihood is not a number; it then steps back.
np.seterr(all="ignore")
X, at, k = np.column_stack(columns), np.array(at), len(columns)
size = np.sqrt(np.mean(X**2, axis=0))


class Model:
    """Random effects of the columns `random`; parameters are b, log of the residual deviation and the entries of Gamma."""

    def __init__(self, used, random, correlated):
        self.X, self.Z, self.random = X[:, used], X[:, random], random
        self.k, self.d = len(used), len(random)
        self.entries = [(i, j) for i in range(self.d) for j in range(i + 1) if correlated or i == j]

    def gamma(self, p, logs=True):
        G = np.zeros((self.d, self.d), dtype=np.asarray(p).dtype)
        for (i, j), value in zip(self.entries, p):
            G[i, j] = np.exp(value) if i == j and logs else value
        return G

    def profile(self, q):
        """Best b and residual variance for given entries relative to the residual deviation, and the log-likelihood."""
        G, A, c, squares, logs, parts = self.gamma(q, False), 0, 0, 0, 0, []
        for i in members:
            V = np.eye(len(i)) + self.Z[i] @ G @ G.T @ self.Z[i].T
            W = np.linalg.solve(V, np.column_stack((self.X[i], y[i])))
            A, c, logs = A + self.X[i].T @ W[:, :-1], c + self.X[i].T @ W[:, -1], logs + np.linalg.slogdet(V)[1]
            parts.append((i, V))
        b = np.linalg.solve(A, c)
        r = y - self.X @ b
        variance = sum(r[i] @ np.linalg.solve(V, r[i]) for i, V in parts) / n
        return b, variance, -(n * np.log(2 * np.pi * variance) + logs + n) / 2

    def value(self, p):
        """The log-likelihood; works for complex p."""
        G, r, v, total = self.gamma(p[self.k + 1:]), y - self.X @ p[:self.k], np.exp(2 * p[self.k]), 0
        for i in members:
            V = v * np.eye(len(i)) + self.Z[i] @ G @ G.T @ self.Z[i].T
            sign, size_ = np.linalg.slogdet(V)
            total = total - (len(i) * np.log(2 * np.pi) + size_ + np.log(sign) + r[i] @ np.linalg.solve(V, r[i])) / 2
        return total

    def gradient(self, p):
        return np.array([self.value(p + 1e-30j * e).imag / 1e-30 for e in np.eye(len(p))])

    def relative(self):
        """The maximum over the relative entries, where variances may be zero."""
        scale = np.array([1 / size[self.random[i]] for i, _ in self.entries])
        best = None
        for start in (0.5, 0.1, 1.5):
            q = np.array([start if i == j else 0.0 for i, j in self.entries])
            for method in ("BFGS", "Nelder-Mead", "BFGS"):
                options = {"gtol": 1e-9} if method == "BFGS" else {"xatol": 1e-9, "fatol": 1e-11, "maxiter": 4000}
                q = scipy.optimize.minimize(lambda u: -self.profile(u * scale)[2], q, method=method, options=options).x
            found = self.profile(q * scale)[2]
            if best is None or found > best[1]:
                best = (q * scale, found)
        return best

    def fit(self):
        """The full maximum, by Newton steps, and the Hessian there."""
        q, _ = self.relative()
        b, variance, _ = self.profile(q)
        G = self.gamma(q, False)
        G = G * np.sign(np.diag(G))
        p = np.concatenate((b, [np.log(variance) / 2], [np.log(G[i, j] ** 2 * variance) / 2 if i == j else G[i, j] * np.sqrt(variance) for i, j in self.entries]))
        for _ in range(4):
            steps = 1e-3 * np.maximum(1e-2, np.abs(p))
            H = np.array([sum(w * (self.gradient(p + a * h * e) - self.gradient(p - a * h * e)) for a, w in ((1, 3 / 4), (2, -3 / 20), (3, 1 / 60))) / h
                          for h, e in zip(steps, np.eye(len(p)))])
            H = (H + H.T) / 2
            p = p - np.linalg.solve(H, self.gradient(p))
        return p, H


def maximum(used, random, correlated):
    if random:
        return Model(used, random, correlated).relative()[1]
    r = y - X[:, used] @ np.linalg.lstsq(X[:, used], y, rcond=None)[0]
    return -n / 2 * (np.log(2 * np.pi * np.mean(r**2)) + 1)


def report(name, slopes, intercept, correlated):
    def put(key, value):
        print(f"{name}.{key},{float(value):.17g}")

    everything, random = list(range(k)), ([0] if intercept else []) + [j for v in slopes for j in blocks[v]]
    model = Model(everything, random, correlated)
    p, H = model.fit()
    value, G, v = model.value(p), model.gamma(p[k + 1:]), np.exp(2 * p[k])
    inverse = [np.linalg.inv(v * np.eye(len(i)) + model.Z[i] @ G @ G.T @ model.Z[i].T) for i in members]
    full, V = np.linalg.inv(-H), np.zeros_like(H)
    V[k:, k:] = full[k:, k:]
    V[:k, :k] = np.linalg.inv(sum(X[i].T @ W @ X[i] for i, W in zip(members, inverse)))
    se = np.sqrt(np.diag(V))
    parameters = lambda d: (d * (d + 1) // 2 if correlated else d)

    def compare(used, kept):
        g, gone = 2 * (value - maximum(used, kept, correlated)), len(random) - len(kept)
        others = k - len(used) + parameters(len(random)) - parameters(len(kept)) - gone
        if gone == 1:
            return g, (st.chi2.sf(g, others + 1) + (st.chi2.sf(g, others) if others else 0)) / 2
        return g, st.chi2.sf(g, others + gone)

    g, chance = compare([0], [j for j in random if j == 0])
    for key, number in (("n", n), ("loglik", value), ("loglik.null", value - g / 2), ("aic", 2 * len(p) - 2 * value),
                        ("bic", np.log(n) * len(p) - 2 * value), ("overall.stat", g), ("overall.p", chance)):
        put(key, number)
    for j, label in enumerate(labels):
        for key, number in (("coef", p[j]), ("se", se[j]), ("stat", p[j] / se[j]), ("p", 2 * st.norm.sf(abs(p[j] / se[j]))),
                            ("lower", p[j] - CRIT * se[j]), ("upper", p[j] + CRIT * se[j])):
            put(f"{key}[{label}]", number)
    R = np.linalg.inv(np.corrcoef(X[:, 1:].T))
    C = np.corrcoef(X[:, 1:].T)
    for v_ in VARIABLES:
        own = blocks[v_]
        g, chance = compare([j for j in everything if j not in own], [j for j in random if j not in own])
        put(f"test.stat[{v_}]", g)
        put(f"test.p[{v_}]", chance)
        o = np.ix_([j - 1 for j in own], [j - 1 for j in own])
        put(f"vif[{v_}]", (np.linalg.det(C[o]) * np.linalg.det(R[o])) ** (1 / len(own)))
        if v_ in slopes:
            g, chance = compare(everything, [j for j in random if j not in own])
            put(f"slope.stat[{v_}]", g)
            put(f"slope.p[{v_}]", chance)
    g, chance = compare(everything, [])
    put("extra.stat", g)
    put("extra.p", chance)

    def delta(f):
        slope = np.array([f(p + 1e-30j * e).imag / 1e-30 for e in np.eye(len(p))])
        return np.sqrt(slope @ V @ slope)

    def spread(q, i, j):
        g_ = model.gamma(q[k + 1:])
        return g_[i] @ g_[j]

    kinds = ["intercept" if j == 0 else labels[j] for j in random]
    deviations = [("groupDeviation" if j == 0 else f"sd {kinds[a]}", lambda q, a=a: np.log(spread(q, a, a)) / 2) for a, j in enumerate(random)]
    for kind, f in deviations + [("residualDeviation", lambda q: q[k])]:
        middle, s = f(p), delta(f)
        for key, number in (("extra", np.exp(middle)), ("extra.se", np.exp(middle) * s), ("extra.lower", np.exp(middle - CRIT * s)),
                            ("extra.upper", np.exp(middle + CRIT * s))):
            put(f"{key}[{kind}]", number)
    if correlated:
        for b in range(len(random)):
            for a in range(b):
                f = lambda q: np.arctanh(spread(q, a, b) / np.sqrt(spread(q, a, a) * spread(q, b, b)))
                middle, s = f(p), delta(f)
                for key, number in (("extra", np.tanh(middle)), ("extra.se", s / np.cosh(middle) ** 2), ("extra.lower", np.tanh(middle - CRIT * s)),
                                    ("extra.upper", np.tanh(middle + CRIT * s))):
                    put(f"{key}[cor {kinds[a]};{kinds[b]}]", number)
    r = y - X @ p[:k]
    effects = np.array([G @ G.T @ model.Z[i].T @ W @ r[i] for i, W in zip(members, inverse)])
    for a, j in enumerate(random):
        mean = p[j] if j else 0
        if j:
            put(f"slope.positive[{kinds[a]}]", st.norm.cdf(mean / np.sqrt(spread(p, a, a))))
        for g in range(5):
            put(f"slope.group[{kinds[a]};{names[g]}]" if j else f"group[{names[g]}]", mean + effects[g, a])
    e, s = at @ p[:k], np.sqrt(at @ V[:k, :k] @ at)
    put("predict", e)
    put("predict.lower", e - CRIT * s)
    put("predict.upper", e + CRIT * s)


report("mixed.routes", ["curvature"], True, True)
report("mixed.routes.independent", ["curvature"], True, False)
report("mixed.routes.alone", ["curvature"], False, True)
report("mixed.routes.three", ["curvature", "surface"], False, True)
