"""Reference results from Python for models with regimes and for models of counts. The filter and smoother of hidden regimes are those of statsmodels; the rest is written from the equations.
Derivatives come from complex steps. Usage: python validate_regimes.py <data folder>"""
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, special, stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

warnings.filterwarnings("ignore")
d = pd.read_csv(Path(sys.argv[1]) / "markets.csv").sort_values("day").reset_index(drop=True)
z95, N = stats.norm.ppf(0.975), 10000


def uniforms(n):
    out, s = np.empty(n), 20000
    for i in range(n):
        s = s * 48271 % 2147483647
        out[i] = s
    return out / 2147483647


class Report:
    def __init__(self, name):
        self.name, self.lines = name, []

    def say(self, key, v):
        self.lines.append(f"{self.name}.{key},{float(v):.15g}")

    def row(self, part, title, b, e, test=True, upper=None):
        self.say(f"{part}[{title}]", b)
        if np.isfinite(e):
            self.say(f"{part}.se[{title}]", e)
            p = 2 * stats.norm.sf(abs(b / e))
            if test and p > 1e-30:
                self.say(f"{part}.p[{title}]", p)
            self.say(f"{part}.upper[{title}]", b + z95 * e if upper is None else upper)

    def sums(self, l, k, n):
        self.say("loglik", l)
        self.say("aicc", score(l, k, n))
        self.say("bic", -2 * l + np.log(n) * k)

    def ljung(self, r, k):
        t = acorr_ljungbox(r, lags=[max(k + 3, min(10, len(r) // 5))], model_df=k)
        self.say("ljung", t.lb_stat.iloc[0])
        self.say("ljung.p", t.lb_pvalue.iloc[0])

    def ahead(self, means, sims, counts=False):
        for h in (1, 2, 6, 12):
            s = np.sort(sims[h - 1])
            low, high = (s[999], s[9749]) if counts else np.quantile(s, [0.1, 0.975])
            self.say(f"ahead[{h}].mean", means[h - 1])
            self.say(f"ahead[{h}].lower80", low)
            self.say(f"ahead[{h}].upper95", high)


def score(l, k, n):
    return -2 * l + 2 * k + 2 * k * (k + 1) / (n - k - 1)


def plain(y, X):
    e = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return score(-len(y) / 2 * (np.log(2 * np.pi * np.mean(e ** 2)) + 1), X.shape[1] + 1, len(y))


def jacobian(f, p):
    return np.array([np.atleast_1d(f(p + 1e-20j * np.eye(len(p))[i])).imag / 1e-20 for i in range(len(p))]).T


def top(f, starts):
    """The highest point of f from several starts."""
    best = None
    for s in starts:
        o = optimize.minimize(lambda p: np.nan_to_num(-f(p).real, nan=1e10, posinf=1e10), s, jac=lambda p: -jacobian(f, p)[0], method="BFGS", options={"gtol": 1e-6})
        if best is None or o.fun < best.fun:
            best = o
    return best.x


def polish(f, p):
    g = lambda p: jacobian(f, p)[0]

    def hess(p):
        slope = lambda j, h: (g(p + h * np.eye(len(p))[j]) - g(p - h * np.eye(len(p))[j])) / (2 * h)
        H = np.array([(4 * slope(j, 5e-4) - slope(j, 1e-3)) / 3 for j in range(len(p))])
        return (H + H.T) / 2
    for _ in range(4):
        p = p - np.linalg.solve(hess(p), g(p))
    return p, np.linalg.inv(-hess(p))


def switching(name, value, K=2, lags=1, x=(), own=False, spread=True, kept=0):
    out = Report(name)
    whole, n = d[value].to_numpy(float), len(d) - kept
    H, y = kept or 12, whole[lags:n]
    X = np.column_stack([np.ones(n - lags)] + [whole[lags - l:n - l] for l in range(1, lags + 1)] + [d[v].to_numpy(float)[lags:n] for v in x])
    m, n1, nt = X.shape[1] - 1, len(y), K * (K - 1)
    mod = MarkovRegression(y, k_regimes=K, trend="n", exog=X, switching_exog=[True] + [own] * m, switching_variance=spread)
    nb, ns, never = m * (K if own else 1), K if spread else 1, []

    def moves(p):
        P, i = np.zeros((K, K), dtype=p.dtype), 0
        for a in range(K):
            for b in range(K):
                P[a, b] = 1
                if a != b:
                    P[a, b] = 0 if i in never else np.exp(p[i])
                    i += 1
        return P / P.sum(axis=1, keepdims=True)

    def params(p):
        # The package wants the chances to go to all regimes but the last, then the coefficients by regime, then the variances.
        v = np.zeros(mod.k_params, dtype=p.dtype)
        P = moves(p)
        for a in range(K):
            v[mod.parameters[a, "regime_transition"]] = P[a, :-1]
            b = [p[nt + a]] + ([p[nt + K + k + (a * m if own else 0)] for k in range(m)])
            v[mod.parameters[a, "exog"]] = b
            v[mod.parameters[a, "variance"]] = np.exp(2 * p[nt + K + nb + (a if spread else 0)])
        return v

    def f(p):
        try:
            return np.sum(mod.loglikeobs(params(p)))
        except (RuntimeError, np.linalg.LinAlgError):
            return np.complex128(-np.inf)
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    starts = []
    for w in (1, 9):
        for v in (e, np.abs(e)):
            g = pd.Series(pd.Series(v).rolling(w, center=True, min_periods=1).mean()).rank(method="first").to_numpy().astype(int)
            g = (g - 1) * K // n1
            s = np.log([e[g == j].std() for j in range(K)])
            starts.append(np.concatenate([np.full(nt, -2.5), [b[0] + e[g == j].mean() for j in range(K)], np.tile(b[1:], K if own else 1), s if spread else [s.mean()]]))
    p = top(f, starts)
    if K > 2:
        never += [i for i in range(nt) if p[i] < -9]
    free = [i for i in range(len(p)) if i not in never]

    def full(q):
        v = np.zeros(len(p), dtype=q.dtype)
        v[free] = q
        return v
    q, V = polish(lambda q: f(full(q)), top(lambda q: f(full(q)), [p[free]]))
    r = mod.smooth(params(full(q)))
    S, before, after = r.smoothed_marginal_probabilities, r.predicted_joint_probabilities.reshape(K, -1, n1).sum(axis=1) if r.predicted_joint_probabilities.ndim > 2 else r.predicted_joint_probabilities, r.filtered_marginal_probabilities
    S, after = (a if a.shape[0] == n1 else a.T for a in (S, after))
    P = moves(full(q))
    before = np.vstack([np.linalg.lstsq(np.vstack([P.T - np.eye(K), np.ones(K)]), np.r_[np.zeros(K), 1], rcond=None)[0], after[:-1] @ P])
    o = np.argsort(S.T @ y / S.sum(axis=0))

    def report(q):
        q = full(q)
        return np.concatenate([q[nt:nt + K][o], q[nt + K:nt + K + nb], np.exp(q[nt + K + nb:]), moves(q)[np.ix_(o, o)].ravel()])
    J, b = jacobian(report, q), report(q)
    se = np.sqrt(np.maximum(0, np.einsum("ij,jk,ik->i", J, V, J)))
    names = [f"Lag {l}" for l in range(1, lags + 1)] + list(x)
    for j in range(K):
        out.row("regression", f"Regime {j + 1}: Intercept", b[j], se[j])
        for k in range(m if own else 0):
            i = K + o[j] * m + k
            out.row("regression", f"Regime {j + 1}: {names[k]}", b[i], se[i])
    for k in range(0 if own else m):
        out.row("regression", names[k], b[K + k], se[K + k])
    for j in range(ns):
        i = K + nb + (o[j] if spread else 0)
        out.row("spread", f"Regime {j + 1}" if spread else "All regimes", b[i], se[i], False, b[i] * np.exp(z95 * se[i] / b[i]))
    for a in range(K):
        for c in range(K):
            i = K + nb + ns + a * K + c
            if K > 2 or a == c:
                zero = b[i] == 0
                out.row("transition", f"Stay in regime {a + 1}" if a == c else f"From regime {a + 1} to {c + 1}", b[i], np.nan if zero else se[i], False, None if zero else special.expit(special.logit(b[i]) + z95 * se[i] / b[i] / (1 - b[i])))
    out.sums(f(full(q)), len(p), n1)
    out.say("plainAICc", plain(y, X))
    q = full(q)
    c, B, s = q[nt:nt + K], (q[nt + K:nt + K + nb].reshape(K, m) if own else np.tile(q[nt + K:nt + K + nb], (K, 1))), np.exp(np.resize(q[nt + K + nb:], K))
    mu = c + X[:, 1:] @ B.T
    mid = (before * mu).sum(axis=1)
    out.ljung((y - mid) / np.sqrt((before * (s ** 2 + mu ** 2)).sum(axis=1) - mid ** 2), lags)
    P, c, B, s = P[np.ix_(o, o)], c[o], B[o], s[o]
    now = after[-1, o]
    A = np.array([now @ np.linalg.matrix_power(P, h) for h in range(1, H + 1)])
    for j in range(K):
        for t in (20, 60, n):
            out.say(f"probability[Regime {j + 1}].{t}", S[t - lags - 1, o[j]])
        for h in (1, 12):
            out.say(f"probability[Regime {j + 1}].ahead{h}", A[h - 1, j])
    later = d[list(x)].to_numpy(float)[np.arange(n, n + H) if kept else np.full(H, n - 1)].reshape(H, len(x))
    base = c + later @ B[:, lags:].T
    # Means by going through the joint chance of a regime and the mean in it, as one linear map.
    means, w, M = [], now, now * (whole[n - 1] if lags else 0)
    for h in range(H):
        w, M = w @ P, M @ P
        M = w * base[h] + (B[:, 0] * M if lags else 0)
        means.append(M.sum())
    u = uniforms(2 * N * H).reshape(H, N, 2)
    last, sims = np.full(N, whole[n - 1]), []
    for h in range(H):
        C = np.cumsum(np.tile(A[0], (N, 1)) if h == 0 else P[state], axis=1)
        state = np.minimum((u[h, :, :1] > C).sum(axis=1), K - 1)
        last = base[h, state] + (B[state, 0] * last if lags else 0) + s[state] * stats.norm.ppf(u[h, :, 1])
        sims.append(last)
    out.ahead(means, sims)
    if kept:
        out.say("kept.rmse", np.sqrt(np.mean((whole[n:] - means) ** 2)))
    out.say("fitted[40]", mid[39 - lags])
    return out.lines


def threshold(name, value, p, delay=None, kept=0):
    out = Report(name)
    whole, n = d[value].to_numpy(float), len(d) - kept
    H, delays = kept or 12, [delay] if delay else list(range(1, p + 1))
    skip, k = max([p] + delays), p + 1
    y = whole[skip:n]
    X, n1 = np.column_stack([np.ones(n - skip)] + [whole[skip - l:n - l] for l in range(1, p + 1)]), n - skip
    least = max(int(np.ceil(0.15 * n1)), k + 1)
    single = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    E = np.column_stack([y, single[:, None] * stats.norm.ppf(uniforms(1000 * n1)).reshape(1000, n1).T])
    squares = lambda A, C: (C * C).sum(axis=0) - ((A.T @ C) * np.linalg.solve(A.T @ A, A.T @ C)).sum(axis=0)
    base, best, pick = squares(X, E), np.full(1001, np.inf), []
    for dl in delays:
        q = whole[skip - dl:n - dl]
        for r in np.unique(q):
            low = q <= r
            if low.sum() >= least and n1 - low.sum() >= least:
                v = squares(X[low], E[low]) + squares(X[~low], E[~low])
                pick.append((v[0], dl, r, low.mean()))
                best = np.minimum(best, v)
    rest, dl, r, share = min(pick)
    low = whole[skip - dl:n - dl] <= r
    near = [q for v, a, q, _ in pick if a == dl and n1 * (v - rest) / rest <= -2 * np.log(1 - np.sqrt(0.95))]
    s2, B = rest / (n1 - 2 * k), []
    for g, use in enumerate((low, ~low)):
        b = np.linalg.lstsq(X[use], y[use], rcond=None)[0]
        se = np.sqrt(s2 * np.diag(np.linalg.inv(X[use].T @ X[use])))
        B.append(b)
        for i in range(k):
            out.row("regression", f"Regime {g + 1}: " + (f"Lag {i}" if i else "Intercept"), b[i], se[i])
    B = np.array(B)
    out.sums(-n1 / 2 * (np.log(2 * np.pi * rest / n1) + 1), 2 * k + 2, n1)
    for key, v in (("threshold", r), ("thresholdLow", min(near)), ("thresholdHigh", max(near)), ("delay", dl), ("lowerShare", share), ("plainAICc", plain(y, X))):
        out.say(key, v)
    fitted = np.where(low, X @ B[0], X @ B[1])
    out.ljung(y - fitted, p)
    stat = n1 * (base - best) / best
    out.say("linearity", stat[0])
    out.say("linearity.p", np.mean(stat[1:] >= stat[0]))
    past, noise, sims = np.tile(whole[n - max(p, dl):n][::-1], (N, 1)), stats.norm.ppf(uniforms(N * H)).reshape(H, N), []
    for h in range(H):
        b = B[(past[:, dl - 1] > r).astype(int)]
        mean = b[:, 0] + (b[:, 1:] * past[:, :p]).sum(axis=1)
        first = mean[0] if h == 0 else first
        sims.append(mean + np.sqrt(s2) * noise[h])
        past = np.column_stack([sims[-1], past[:, :-1]])
    means = np.r_[first, np.mean(sims, axis=1)[1:]]
    out.ahead(means, sims)
    if kept:
        out.say("kept.rmse", np.sqrt(np.mean((whole[n:] - means) ** 2)))
    out.say("fitted[40]", fitted[39 - skip])
    return out.lines


def counts(name, value, p=1, q=1, log=True, nb=True, x=(), kept=0):
    out = Report(name)
    whole, n = d[value].to_numpy(float), len(d) - kept
    H, y, k = kept or 12, whole[:n], 1 + p + q + len(x)
    X, m = d[list(x)].to_numpy(float)[:n], y.mean()
    g = np.log1p if log else (lambda v: v)
    past = np.column_stack([np.r_[np.full(l, g(m)), g(y)[:-l]] for l in range(1, p + 1)])

    def states(b):
        outside, s = b[0] + past @ b[1:1 + p] + X @ b[1 + p + q:k], []
        for t in range(n):
            s.append(outside[t] + sum(b[1 + p + l] * (s[t - 1 - l] if t > l else (np.log(m) if log else m)) for l in range(q)))
        return np.array(s)

    def f(b):
        s = states(b)
        mu = np.exp(s) if log else s
        if not np.all(np.isfinite(mu)) or np.any(mu.real <= 0):
            return np.complex128(-np.inf)
        l = np.sum(y * np.log(mu)) - special.gammaln(y + 1).sum()
        if not nb:
            return l - np.sum(mu)
        z = np.exp(b[k])
        return l + np.sum(special.loggamma(y + z + 0j) - special.loggamma(z + 0j) + z * np.log(z) - (y + z) * np.log(mu + z))
    starts = []
    for b, a in ((0.2, 0.3), (0.4, 0.4)):
        a = a if q else 0
        starts.append(np.r_[np.log(m) * (1 - a) - b * np.log1p(m) if log else m * (1 - a - b), np.full(p, b / p), np.full(q, a / max(q, 1)), np.zeros(len(x)), [2.0] if nb else []])
    b, V = polish(f, top(f, starts))
    l, se = f(b).real, np.sqrt(np.diag(V))
    s = states(b)
    mu, z = np.exp(s) if log else s, np.exp(b[k]) if nb else np.inf
    titles = ["Intercept"] + [f"Count lag {i}" for i in range(1, p + 1)] + [f"{'Log mean' if log else 'Mean'} lag {i}" for i in range(1, q + 1)] + list(x)
    for i, t in enumerate(titles):
        out.row("regression", t, b[i], se[i])
    if nb:
        out.row("dispersion", "φ", z, z * se[k], False, z * np.exp(z95 * se[k]))
    out.sums(l, len(b), n)
    out.say("memory", b[1:1 + p + q].sum())
    e = (y - mu) / np.sqrt(mu + mu ** 2 / z)
    out.say("dispersion", np.sum(e ** 2) / (n - len(b)))
    out.ljung(e, p + q)
    later = d[list(x)].to_numpy(float)[np.arange(n, n + H) if kept else np.full(H, n - 1)].reshape(H, len(x))
    outside = b[0] + later @ b[1 + p + q:k]

    def go(draw):
        C, V, Y, M = np.tile(y[::-1][:p], (N, 1)), np.tile(s[::-1][:q], (N, 1)), [], []
        for h in range(H):
            v = outside[h] + g(C) @ b[1:1 + p] + V @ b[1 + p:1 + p + q]
            M.append(np.exp(v) if log else v)
            Y.append(draw(h, M[-1]))
            C, V = np.column_stack([Y[-1], C])[:, :p], np.column_stack([v, V])[:, :q]
        return np.array(Y), np.array(M)
    u = uniforms(N * H).reshape(H, N)
    Y, M = go(lambda h, mean: stats.nbinom.ppf(u[h], z, z / (z + mean)) if nb else stats.poisson.ppf(u[h], mean))
    means = np.r_[M[0, 0], Y.mean(axis=1)[1:]] if log else go(lambda h, mean: mean)[1][:, 0]
    out.ahead(means, Y, True)
    if kept:
        out.say("kept.rmse", np.sqrt(np.mean((whole[n:] - means) ** 2)))
    out.say("fitted[40]", mu[39])
    return out.lines


work = [(switching, ("switching", "pulse"), {}), (switching, ("switching.all", "pulse"), dict(x=("heat",), own=True, kept=12)), (switching, ("switching.three", "pulse"), dict(K=3, lags=0, spread=False)),
        (threshold, ("threshold", "turn", 2), {}), (threshold, ("threshold.set", "turn", 1, 2), dict(kept=12)), (threshold, ("threshold.ties", "arrivals", 1), {}), (threshold, ("threshold.none", "returns", 3), {}),
        (counts, ("counts", "arrivals"), dict(x=("heat",))), (counts, ("counts.linear", "arrivals"), dict(log=False, x=("heat",), kept=12)),
        (counts, ("counts.poisson", "arrivals"), dict(p=2, q=0, nb=False)), (counts, ("counts.linear.poisson", "arrivals"), dict(log=False, nb=False))]
if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        for job in [pool.submit(f, *a, **k) for f, a, k in work]:
            print("\n".join(job.result()))
