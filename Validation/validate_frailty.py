"""The Cox model with a normal random intercept, written separately with NumPy. Docs/Maths.md, section 20.
    python3 validate_frailty.py <data folder>
"""
import csv, os, sys
import numpy as np
from scipy import stats
from scipy.optimize import brentq

crit = stats.norm.ppf(0.975)


class Frailty:
    """Sums over the rows at risk are taken for each of the ended durations. The parameters are b and the group effects v themselves."""
    def __init__(self, X, g, time, ended):
        self.X, self.time, self.ended, self.p, self.q = X - X.mean(0), time, ended, X.shape[1], g.max() + 1
        self.A = np.hstack([self.X, np.eye(self.q)[g]])
        self.times = np.unique(time[ended])
        # One line for each ended duration: its time, and the share of the tied rows that is left out.
        lines = [(k, l / m) for k, m in enumerate(((time == t) & ended).sum() for t in self.times) for l in range(m)]
        self.where, self.share = np.array([a for a, _ in lines]), np.array([b for _, b in lines])
        self.risk = (time[None, :] >= self.times[:, None]).astype(float)
        self.tied = ((time[None, :] == self.times[:, None]) & ended[None, :]).astype(float)

    def partial(self, eta, full=True):
        w = np.exp(eta)
        totals = (self.risk @ w)[self.where] - self.share * (self.tied @ w)[self.where]
        value = eta[self.ended].sum() - np.log(totals).sum()
        if not full: return value
        own = w * (self.risk.T @ np.bincount(self.where, 1 / totals) - self.tied.T @ np.bincount(self.where, self.share / totals))
        WA = w[:, None] * self.A
        means = ((self.risk @ WA)[self.where] - self.share[:, None] * (self.tied @ WA)[self.where]) / totals[:, None]
        return value, self.A.T @ (self.ended - own), self.A.T @ (own[:, None] * self.A) - means.T @ means

    def at(self, s, start=None):
        """The peak for log sigma = s: the approximation, b and v together, and the penalized information."""
        penalty = np.r_[np.zeros(self.p), np.full(self.q, np.exp(-2 * s))]
        t = np.zeros(self.p + self.q) if start is None else start
        f = lambda t: self.partial(self.A @ t, False) - penalty @ t ** 2 / 2
        for _ in range(200):
            _, gradient, information = self.partial(self.A @ t)
            gradient, information = gradient - penalty * t, information + np.diag(penalty)
            step = np.linalg.solve(information, gradient); size, now = 1.0, f(t)
            while f(t + size * step) < now - 1e-9: size /= 2
            t = t + size * step
            if gradient @ step < 1e-22: break
        value, _, information = self.partial(self.A @ t); information = information + np.diag(penalty)
        return value - penalty @ t ** 2 / 2 - np.linalg.slogdet(information[self.p:, self.p:])[1] / 2 - self.q * s, t, information

    def fit(self):
        plain = Cox(self)
        grid = np.arange(-3, 1.01, 0.25); values = [self.at(s)[0] for s in grid]; s = grid[int(np.argmax(values))]
        # A polynomial through values at Chebyshev points near the top gives the derivatives.
        for half in (0.25, 0.12, 0.12, 0.12):
            nodes = np.cos(np.pi * (np.arange(13) + 0.5) / 13); _, warm, _ = self.at(s)
            curve = np.polynomial.chebyshev.Chebyshev(np.polynomial.chebyshev.chebfit(nodes, [self.at(s + half * z, warm)[0] for z in nodes], 12))
            one, two = curve.deriv(), curve.deriv(2)
            z = brentq(one, -1, 1, xtol=1e-15) if one(-1) * one(1) < 0 else np.sign(one(0)); s, bend = s + half * z, two(z) / half ** 2
        self.s, self.var, self.ordinary = s, -1 / bend, plain
        self.value, t, information = self.at(s)
        self.b, self.v, self.V = t[:self.p], t[self.p:], np.linalg.inv(information)[:self.p, :self.p]
        return self


def Cox(m):
    """The largest partial likelihood without groups."""
    b = np.zeros(m.p)
    for _ in range(50 if m.p else 0):
        _, gradient, information = m.partial(m.X @ b); b = b + np.linalg.solve(information[:m.p, :m.p], gradient[:m.p])
    return m.partial(m.X @ b, False)


def report(name, rows, time, vars, refs, point, group):
    def put(key, value): print(f"{name}.{key},{float(value)!r}")
    rows = [r for r in rows if all(r[c] not in ("", "NA") for c in [time, "cleared", group, *vars])]
    columns, labels, term = [], [], []
    for i, v in enumerate(vars):
        if v in refs:
            for level in sorted({r[v] for r in rows} - {refs[v]}): columns.append([float(r[v] == level) for r in rows]); labels.append(f"{v}={level}"); term.append(i)
        else: columns.append([float(r[v]) for r in rows]); labels.append(v); term.append(i)
    X, term = np.array(columns).T, np.array(term); names = sorted({r[group] for r in rows}); g = np.array([names.index(r[group]) for r in rows])
    time, ended = np.array([float(r[time]) for r in rows]), np.array([r["cleared"] == "Yes" for r in rows]); n, k = len(rows), X.shape[1] + 1
    f, null = Frailty(X, g, time, ended).fit(), Frailty(X[:, :0], g, time, ended).fit(); ratio = 2 * (f.value - null.value)
    put("n", n); put("loglik", f.value); put("loglik.null", null.value); put("aic", 2 * k - 2 * f.value); put("bic", np.log(n) * k - 2 * f.value)
    put("overall.stat", ratio); put("overall.p", stats.chi2.sf(ratio, k - 1))
    for j in range(5): put(f"group[{names[j]}]", f.v[j])
    w = np.exp(f.X @ f.b + f.v[g]); totals = (f.risk @ w)[f.where] - f.share * (f.tied @ w)[f.where]; steps = np.bincount(f.where, 1 / totals)
    # In the survival curve the coefficients multiply the values themselves, which only moves the baseline.
    left = np.cumprod(1 - f.tied.sum(1) / f.risk.sum(1))
    # The app draws the fitted curve at no more than 200 of the times; compared is the last point drawn.
    m = len(f.times); drawn = f.times if m <= 200 else f.times[np.arange(200) * (m - 1) // 199]
    for t in (10, 30, 60):
        last = np.searchsorted(f.times, t, side="right"); put(f"km[{t}]", left[last - 1])
        last = np.searchsorted(f.times, drawn[drawn <= t].max(), side="right"); put(f"survival[{t}]", np.exp(-steps[:last].sum() * w).mean())
    se = np.sqrt(np.diag(f.V)); z = f.b / se
    for j, l in enumerate(labels):
        for key, values in (("coef", f.b), ("se", se), ("stat", z), ("p", 2 * stats.norm.sf(np.abs(z))), ("lower", f.b - crit * se), ("upper", f.b + crit * se)): put(f"{key}[{l}]", values[j])
    sigma, own = np.exp(f.s), np.sqrt(f.var)
    put("extra[groupDeviation]", sigma); put("extra.se[groupDeviation]", sigma * own); put("extra.lower[groupDeviation]", sigma * np.exp(-crit * own)); put("extra.upper[groupDeviation]", sigma * np.exp(crit * own))
    put("extra.stat", 2 * (f.value - f.ordinary)); put("extra.p", stats.chi2.sf(2 * (f.value - f.ordinary), 1) / 2)
    C = np.corrcoef(X.T)
    for i, v in enumerate(vars):
        o = term == i; ratio = 2 * (f.value - Frailty(X[:, ~o], g, time, ended).fit().value); put(f"test.stat[{v}]", ratio); put(f"test.p[{v}]", stats.chi2.sf(ratio, o.sum()))
        put(f"vif[{v}]", (np.linalg.det(C[np.ix_(o, o)]) * np.linalg.det(C[np.ix_(~o, ~o)]) / np.linalg.det(C)) ** (1 / o.sum()))
    x = np.array([float(l == f"{vars[i]}={point[vars[i]]}") if vars[i] in refs else point[vars[i]] - X[:, j].mean() for j, (l, i) in enumerate(zip(labels, term))])
    e, s = x @ f.b, np.sqrt(x @ f.V @ x); put("predict", np.exp(e)); put("predict.lower", np.exp(e - crit * s)); put("predict.upper", np.exp(e + crit * s))


if __name__ == "__main__":
    read = lambda f: list(csv.DictReader(open(os.path.join(sys.argv[1], f)))); four, refs = ["traffic_thousands", "curvature", "surface", "median"], {"surface": "Good", "median": "No"}
    corridors, routes = read("corridors.csv"), read("routes.csv"); point = {"traffic_thousands": 12, "curvature": 3, "surface": "Poor", "median": "Yes"}
    report("cox.corridors", corridors, "clearance_min", four, refs, point, "corridor")
    report("cox.routes", routes, "clearance_min", four, refs, {**point, "curvature": 2}, "route")
    for r in corridors: r["steps"] = np.ceil(float(r["clearance_min"]) / 15) if r["clearance_min"] not in ("", "NA") else "NA"
    report("cox.tied", corridors, "steps", four[:2], {}, point, "corridor")
