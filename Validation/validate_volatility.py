"""Reference results from Python for models of volatility. Prints key,value pairs.

The likelihoods are written here from the equations in Docs/Maths.md, and their slopes come from complex steps. Usage: validate_volatility.py <data folder>
"""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy.optimize
import scipy.special as sp
import scipy.stats as st
from statsmodels.stats.diagnostic import acorr_ljungbox

with open(Path(sys.argv[1]) / "markets.csv") as f:
    table = sorted(csv.DictReader(f), key=lambda r: int(r["day"]))
data = {k: np.array([float(r[k]) for r in table]) for k in ("calm", "returns")}
aicc = lambda l, k, n: -2 * l + 2 * k + 2 * k * (k + 1) / (n - k - 1)


class Volatility:
    def __init__(self, y, kind, a=1, b=1, m=0, t=False):
        self.y, self.kind, self.a, self.b, self.m, self.t = y, kind, a, b, m, t
        self.log, self.asym = kind == "egarch", kind != "garch"
        self.w = m + 1
        self.A = slice(m + 2, m + 2 + a)
        self.G = slice(m + 2 + a, m + 2 + 2 * a if self.asym else m + 2 + a)
        self.B = slice(self.G.stop, self.G.stop + b)
        self.k, self.n = self.B.stop + t, len(y) - m

    def size(self, p):
        if not self.t:
            return np.sqrt(2 / np.pi)
        nu = 2 + np.exp(p[-1])
        return np.sqrt((nu - 2) / np.pi) * np.exp(sp.loggamma((nu - 1) / 2 + 0j) - sp.loggamma(nu / 2 + 0j))

    def run(self, P, side=None):
        """Errors, variances and the log-likelihood for every column of parameters. None where there is no variance."""
        P, y, m, n = np.atleast_2d(np.asarray(P).T).T, self.y, self.m, self.n
        r = P.real
        if not self.log and (np.any(r[self.w] <= 0) or np.any(r[self.A] < 0) or np.any(r[self.B] < 0) or (self.asym and np.any(r[self.A] + r[self.G] < 0))):
            return None
        e = y[m:, None] - P[0] - sum(P[1 + i] * y[m - 1 - i:len(y) - 1 - i, None] for i in range(m))
        sign = np.sign(e.real) if side is None else np.repeat(side[:, None], P.shape[1], 1)
        v = np.empty(e.shape, e.dtype if np.iscomplexobj(P) else float)
        start = np.mean(e ** 2, axis=0)
        first = max(self.a, self.b)
        v[:first] = np.log(start) if self.log else start
        size = self.size(P)
        size = size if np.iscomplexobj(P) else np.real(size)
        z = np.empty_like(v)
        for i in range(n):
            if i >= first:
                x = P[self.w].copy()
                for j in range(self.a):
                    s = i - 1 - j
                    if self.log:
                        x += P[self.A][j] * (sign[s] * z[s] - size) + P[self.G][j] * z[s]
                    else:
                        x += (P[self.A][j] + (P[self.G][j] * (sign[s] < 0) if self.asym else 0)) * e[s] ** 2
                for j in range(self.b):
                    x += P[self.B][j] * v[i - 1 - j]
                if not np.all(np.isfinite(x)) or (self.log and np.any(abs(x.real) > 500)) or (not self.log and np.any(x.real <= 0)):
                    return None
                v[i] = x
            if self.log:
                z[i] = e[i] * np.exp(-v[i] / 2)
        h = np.exp(v) if self.log else v
        if self.t:
            nu = 2 + np.exp(P[-1])
            c = sp.loggamma((nu + 1) / 2 + 0j) - sp.loggamma(nu / 2 + 0j)
            l = np.sum(c - np.log(np.pi * (nu - 2)) / 2 - np.log(h) / 2 - (nu + 1) / 2 * np.log(1 + e ** 2 / h / (nu - 2)), axis=0)
        else:
            l = np.sum(-np.log(2 * np.pi) / 2 - np.log(h) / 2 - e ** 2 / h / 2, axis=0)
        return e, h, l

    def value(self, p):
        r = self.run(p)
        return -np.inf if r is None else float(np.real(r[2][0]))

    def slope(self, p, side=None):
        r = self.run(p[:, None] + 1e-30j * np.eye(self.k), side)
        return None if r is None else r[2].imag / 1e-30

    def curvature(self, p, u, side):
        f = lambda h, j: (self.slope(p + h * np.eye(self.k)[j], side) - self.slope(p - h * np.eye(self.k)[j], side)) / (2 * h)
        H = np.array([(4 * f(u[j] / 2, j) - f(u[j], j)) / 3 for j in range(self.k)])
        return (H + H.T) / 2

    def sides(self, p):
        return np.sign(self.run(p)[0][:, 0].real)

    def climb(self, p, u, at=None):
        """Newton's method. With `at` that error is held at 0, where EGARCH has a corner, and the constant follows from it."""
        y, m, J = self.y, self.m, np.eye(self.k)
        if at is not None:
            J[0, 1:1 + m] = -y[at + m - 1 - np.arange(m)]
            J = J[:, 1:]

        def hold(p):
            if at is not None:
                p[0] = y[at + m] - p[1:1 + m] @ y[at + m - 1 - np.arange(m)]
            return p
        p, size = hold(p.copy()), np.inf
        for _ in range(25):
            g = J.T @ self.slope(p)
            move = -np.linalg.solve(J.T @ self.curvature(p, u, self.sides(p)) @ J, g)
            new = p.copy()
            new[-len(move):] += move
            if self.run(hold(new)) is None:
                break
            p, size = new, abs(move @ g)
            if size < 1e-20:
                break
        size = abs(move @ (J.T @ self.slope(p)))
        return p, self.value(p) if size < 1e-12 else -np.inf

    def fit(self):
        y, best = self.y, None
        s = np.var(y)
        for a in (0.05, 0.15):
            for b in (0.5, 0.8) if self.b else (0,):
                p = np.zeros(self.k)
                p[0], p[self.A] = y.mean(), a / self.a
                p[self.B] = np.array([0.7, 0.3]) * b if self.b == 2 else b
                p[self.w] = np.log(s) * (1 - b) if self.log else s * (1 - a - b)
                p[self.G] = -0.03 if self.log else 0.02
                if self.t:
                    p[-1] = np.log(6)
                u = np.maximum(abs(p), 0.05)

                def both(q):
                    g = self.slope(q * u)
                    return (1e10, np.zeros(self.k)) if g is None else (-self.value(q * u), -g * u)
                o = scipy.optimize.minimize(both, p / u, jac=True, method="BFGS", options={"gtol": 1e-7, "maxiter": 500})
                if best is None or o.fun < best[1]:
                    best = o.x * u, o.fun
        p = best[0]
        u = np.maximum(abs(p), 0.01) * 1e-5
        u = 1e-3 * np.sqrt(abs(np.diag(np.linalg.inv(self.curvature(p, u, self.sides(p))))))
        q, l = self.climb(p, u)
        if not np.isfinite(l):
            near = np.argsort(abs(self.run(p)[0][:, 0]))[:6]
            q, l = max((self.climb(p, u, at) for at in near), key=lambda r: r[1])
        self.p, self.l, self.ok = q, l, np.isfinite(l)
        self.e, self.h = (x[:, 0].real for x in self.run(q)[:2])
        side = np.where(abs(self.e) < 1e-13, 0, np.sign(self.e))
        self.V = np.linalg.inv(-self.curvature(q, u, side))
        self.ok = self.ok and np.all(np.diag(self.V) > 0)
        return self


def report(name, value, kind, a=1, b=1, m=0, t=False, kept=0):
    lines = []
    say = lambda key, x: lines.append(f"{name}.{key},{float(x):.15g}")
    full = data[value]
    y = full[:len(full) - kept]
    M = Volatility(y, kind, a, b, m, t).fit()
    p, se, e, h, n = M.p, np.sqrt(np.diag(M.V)), M.e, M.h, len(y)
    nu = 2 + np.exp(p[-1]) if t else np.inf
    titles = ["Constant", *(f"AR {i + 1}" for i in range(m)), "ω",
              *(("Size of the error lag " if M.log else "Squared error (α) lag ") + str(i + 1) for i in range(a)),
              *(("Sign of the error lag " if M.log else "Extra if below zero (γ) lag ") + str(i + 1) for i in range(a) if M.asym),
              *(("Log variance (β) lag " if M.log else "Variance (β) lag ") + str(i + 1) for i in range(b))]
    for i, title in enumerate(titles):
        part = "regression" if i <= m else "variance"
        say(f"{part}[{title}]", p[i])
        say(f"{part}.se[{title}]", se[i])
        chance = 2 * st.norm.sf(abs(p[i] / se[i]))
        if i != M.w and chance > 1e-30:
            say(f"{part}.p[{title}]", chance)
        say(f"{part}.upper[{title}]", p[i] + st.norm.ppf(0.975) * se[i])
    if t:
        say("variance[Degrees of freedom (ν)]", nu)
        say("variance.se[Degrees of freedom (ν)]", (nu - 2) * se[-1])
        say("variance.upper[Degrees of freedom (ν)]", 2 + np.exp(p[-1] + st.norm.ppf(0.975) * se[-1]))
    say("loglik", M.l)
    say("aicc", aicc(M.l, M.k, M.n))
    say("bic", -2 * M.l + np.log(M.n) * M.k)
    rest = p[M.B].sum() + (0 if M.log else p[M.A].sum() + p[M.G].sum() / 2)
    say("persistence", rest)
    if 0 < rest < 1:
        say("halfLife", np.log(0.5) / np.log(rest))
        long = p[M.w] / (1 - rest)
        say("longRunDeviation", np.sqrt(np.exp(long) if M.log else long))
    z = e / np.sqrt(h)
    test = acorr_ljungbox(z, lags=[max(m + 3, 10)], model_df=m)
    say("ljung", test.lb_stat.iloc[0])
    say("ljung.p", test.lb_pvalue.iloc[0])
    q = z ** 2
    X = np.column_stack([np.ones(M.n - 10), *(q[10 - i:M.n - i] for i in range(1, 11))])
    r = q[10:] - X @ np.linalg.lstsq(X, q[10:], rcond=None)[0]
    lm = len(r) * (1 - r @ r / np.sum((q[10:] - q[10:].mean()) ** 2))
    say("arch.lags", 10)
    say("arch", lm)
    say("arch.p", st.chi2.sf(lm, 10))
    for at in (20, 60, n):
        say(f"volatility.{at}", np.sqrt(h[at - 1 - m]))
    v, level = list(np.log(h) if M.log else h), list(y)
    for i in range(12):
        x = p[M.w]
        for j in range(a):
            s = M.n + i - 1 - j
            g = p[M.G][j] if M.asym else 0
            if M.log:
                x += p[M.A][j] * (abs(z[s]) - np.real(M.size(p))) + g * z[s] if s < M.n else 0
            else:
                x += (p[M.A][j] + g * (e[s] < 0)) * e[s] ** 2 if s < M.n else (p[M.A][j] + g / 2) * v[s]
        x += sum(p[M.B][j] * v[M.n + i - 1 - j] for j in range(b))
        v.append(x)
        level.append(p[0] + sum(p[1 + j] * level[n + i - 1 - j] for j in range(m)))
    ahead = np.exp(v[M.n:]) if M.log else np.array(v[M.n:])
    say("volatility.ahead1", np.sqrt(ahead[0]))
    say("volatility.ahead12", np.sqrt(ahead[11]))
    psi = [1.0]
    for i in range(1, 12):
        psi.append(sum(p[1 + j] * psi[i - 1 - j] for j in range(min(i, m))))
    reach = (lambda c: st.t.ppf(c, nu) * np.sqrt((nu - 2) / nu)) if t else st.norm.ppf
    for i in (1, 2, 6, 12):
        s = np.sqrt(np.dot(np.array(psi[:i][::-1]) ** 2, ahead[:i]))
        say(f"ahead[{i}].mean", level[n + i - 1])
        say(f"ahead[{i}].lower80", level[n + i - 1] - reach(0.9) * s)
        say(f"ahead[{i}].upper95", level[n + i - 1] + reach(0.975) * s)
    if kept:
        say("kept.rmse", np.sqrt(np.mean((full[n:] - level[n:n + kept]) ** 2)))
    say("fitted[40]", y[39] - e[39 - m])
    return "\n".join(lines)


def score(form):
    try:
        M = Volatility(data["returns"], *form[:3], 0, form[3]).fit()
        return aicc(M.l, M.k, M.n) if M.ok else np.inf
    except (np.linalg.LinAlgError, TypeError):
        return np.inf


def run(arguments):
    return report(*arguments)


if __name__ == "__main__":
    shapes = [("garch", 1, 0), ("garch", 2, 0), ("garch", 1, 1), ("garch", 2, 1), ("garch", 1, 2), ("gjr", 1, 1), ("egarch", 1, 1)]
    forms = [(*s, t) for t in (False, True) for s in shapes]
    with ProcessPoolExecutor(4) as pool:
        scores = pool.map(score, forms)
        for text in pool.map(run, [("arch", "calm", "garch", 2, 0), ("garch", "calm", "garch"), ("garch.t", "returns", "garch", 1, 1, 0, True), ("garch.ar", "returns", "garch", 1, 1, 2),
                                   ("gjr", "returns", "gjr"), ("gjr.t", "returns", "gjr", 1, 1, 1, True, 12), ("egarch", "returns", "egarch"), ("egarch.t", "returns", "egarch", 1, 1, 0, True)]):
            print(text)
        scores = list(scores)
    order = np.argsort(scores, kind="stable")
    kind, a, b, t = forms[order[0]]
    print(report("volatility.automatic", "returns", kind, a, b, 0, t))
    print(f"volatility.automatic.tried,{len(forms)}")
    for i in range(3):
        print(f"volatility.automatic.rank[{i + 1}],{scores[order[i]]:.15g}")
