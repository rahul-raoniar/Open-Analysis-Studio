"""Reference results from Python for models of several series: VAR, the Johansen tests and VECM, with statsmodels where it has them. Prints key,value pairs. Usage: validate_systems.py <data folder>"""
import csv
import sys
import warnings
from pathlib import Path

import numpy as np
import scipy.stats as st
from statsmodels.tsa.api import VAR
from statsmodels.tsa.vector_ar.vecm import VECM, coint_johansen

warnings.filterwarnings("ignore")
with open(Path(sys.argv[1]) / "system.csv") as f:
    table = sorted(csv.DictReader(f), key=lambda r: int(r["month"]))
read = lambda names: np.array([[float(r[k]) for k in names] for r in table])
steps, z80, z95 = 12, st.norm.ppf(0.9), st.norm.ppf(0.975)


def score(l, m, k, n):
    return -2 * l + 2 * n * m / (n - (m - k * (k + 1) / 2) / k - k - 1)


def likelihood(u):
    n, k = u.shape
    return -n / 2 * (k * (np.log(2 * np.pi) + 1) + np.linalg.slogdet(u.T @ u / n)[1])


def rows(say, part, group, titles, b, se, df):
    law = st.t(df) if df else st.norm
    for title, x, s in zip(titles, b, se):
        key, p = f"[{group}: {title}]", 2 * law.sf(abs(x / s))
        say(part + key, x)
        say(f"{part}.se{key}", s)
        if p > 1e-30:
            say(f"{part}.p{key}", p)
        say(f"{part}.upper{key}", x + law.ppf(0.975) * s)


def report(say, names, y, full, c, A, responses, errors, u, df, m, rank, lags):
    """What follows from the coefficients of the levels. `errors` are those of the responses."""
    n, k = u.shape
    p, sigma = len(A), u.T @ u / df
    l = likelihood(u)
    say("loglik", l)
    say("aicc", score(l, m, k, n))
    say("bic", -2 * l + np.log(n) * m)
    if rank is None:
        F = np.zeros((k * p, k * p))
        F[:k] = np.hstack(A)
        F[k:, :-k] = np.eye(k * (p - 1))
        say("largestRoot", max(abs(np.linalg.eigvals(F))))
    H, inverse = max(lags + 3, 10), np.linalg.inv(u.T @ u / n)
    C = [u[h:].T @ u[:n - h] / n for h in range(H + 1)]
    q = n ** 2 * sum(np.trace(C[h].T @ inverse @ C[h] @ inverse) / (n - h) for h in range(1, H + 1))
    dq = k * k * (H - p) if rank is None else k * k * (H - p + 1) - k * rank
    for key, x in (("portmanteau.lags", H), ("portmanteau.df", dq), ("portmanteau", q), ("portmanteau.p", st.chi2.sf(q, dq))):
        say(key, x)
    if rank is not None:
        say("relations", rank)
    for j in range(k):
        for i in range(k):
            for h in (0, 1, 4, 12):
                say(f"response[{names[j]} to {names[i]};{h}]", responses[h][i, j])
                say(f"response.upper[{names[j]} to {names[i]};{h}]", responses[h][i, j] + z95 * errors[h][i, j])
    parts = np.cumsum(responses[:steps] ** 2, axis=0)
    for i in range(k):
        for h in (1, 5, 12):
            for j in range(k):
                say(f"share[{names[i]} from {names[j]};{h}]", parts[h - 1][i, j] / parts[h - 1][i].sum())
    say("correlation", sigma[1, 0] / np.sqrt(sigma[0, 0] * sigma[1, 1]))
    path = list(y)
    for _ in range(steps):
        path.append(c + sum(a @ path[-1 - i] for i, a in enumerate(A)))
    ahead, s = np.array(path[len(y):]), np.sqrt(parts.sum(2))
    for h in (1, 2, 6, 12):
        say(f"ahead[{h}].mean", ahead[h - 1, 0])
        say(f"ahead[{h}].lower80", ahead[h - 1, 0] - z80 * s[h - 1, 0])
        say(f"ahead[{h}].upper95", ahead[h - 1, 0] + z95 * s[h - 1, 0])
    for i in range(1, k):
        for h in (1, 12):
            say(f"ahead[{names[i]};{h}].mean", ahead[h - 1, i])
            say(f"ahead[{names[i]};{h}].upper95", ahead[h - 1, i] + z95 * s[h - 1, i])
    if len(full) > len(y):
        say("kept.rmse", np.sqrt(np.mean((full[len(y):, 0] - ahead[:len(full) - len(y), 0]) ** 2)))
    say("fitted[40]", y[39, 0] - u[39 - (len(y) - n), 0])


def best(say, y):
    """The numbers of lags from 1 to 8 by AICc, over the same values."""
    k, scores = y.shape[1], []
    for p in range(1, 9):
        fit = VAR(y[8 - p:]).fit(p)
        scores.append(score(likelihood(fit.resid), k * (k * p + 1) + k * (k + 1) // 2, k, fit.nobs))
    say("tried", 8)
    for i, x in enumerate(sorted(scores)[:3]):
        say(f"rank[{i + 1}]", x)
    return int(np.argmin(scores)) + 1


def var(name, names, p=None, kept=0):
    say = lambda key, x: print(f"{name}.{key},{float(x):.15g}")
    full = read(names)
    y, k = full[:len(full) - kept], len(names)
    p = p or best(say, y)
    fit = VAR(y).fit(p)
    titles = ["Constant", *(f"{v} lag {i + 1}" for i in range(p) for v in names)]
    for j in range(k):
        rows(say, "regression", names[j], titles, fit.params[:, j], fit.stderr[:, j], fit.df_resid)
    for e in range(k):
        for g in range(k):
            if e != g:
                # The test of one equation, with its own degrees of freedom.
                test = fit.test_causality(e, g, kind="f")
                key = f"[{names[g]} to {names[e]}]"
                say("granger" + key, test.test_statistic)
                say("granger.p" + key, st.f.sf(test.test_statistic, p, fit.df_resid))
    irf = fit.irf(steps)
    report(say, names, y, full, fit.intercept, list(fit.coefs), irf.orth_irfs, irf.stderr(orth=True), np.asarray(fit.resid), fit.df_resid, k * (k * p + 1) + k * (k + 1) // 2, None, p)


def vecm(name, names, lags=None, rank=None):
    say = lambda key, x: print(f"{name}.{key},{float(x):.15g}")
    y, k = read(names), len(names)
    lags = best(say, y) - 1 if lags is None else lags
    tests = coint_johansen(y, 0, lags)
    trace, largest = tests.trace_stat, tests.max_eig_stat
    if lags == 0:
        # Without lags statsmodels does not take out the constant in the same way, so this case follows from canonical correlations.
        a, b = (np.linalg.qr(x - x.mean(0))[0] for x in (np.diff(y, axis=0), y[:-1]))
        largest = -len(a) * np.log(1 - np.linalg.svd(a.T @ b)[1] ** 2)
        trace = np.cumsum(largest[::-1])[::-1]
    for r in range(k):
        say(f"rank.trace[{r}]", trace[r])
        say(f"rank.largest[{r}]", largest[r])
        say(f"rank.limit[{r}]", tests.trace_stat_crit_vals[r, 1])
        say(f"rank.largest.limit[{r}]", tests.max_eig_stat_crit_vals[r, 2])
    if rank is None:
        rank = next((r for r in range(k) if trace[r] < tests.trace_stat_crit_vals[r, 1]), k - 1)
    dy, p = np.diff(y, axis=0), lags + 1
    Z = dy[lags:]
    n = len(Z)
    short = np.column_stack([np.ones(n), *(dy[lags - i:len(dy) - i] for i in range(1, lags + 1))])
    d = 1 + rank + k * lags
    df = n - d
    if rank:
        fit = VECM(y, k_ar_diff=lags, coint_rank=rank, deterministic="co").fit()
        beta, alpha, gamma, const, u = fit.beta, fit.alpha, fit.gamma, fit.det_coef[:, 0], fit.resid.reshape(-1, k) if fit.resid.shape[1] == k else fit.resid.T
        # statsmodels divides by the number of values, and the app by the degrees of freedom. The long-run relation has the other sign there.
        wider = np.sqrt(n / df)
        se_beta = fit.stderr_beta.reshape(k, rank)
        for j in range(rank):
            rows(say, "longRun", names[j], names[rank:], -beta[rank:, j], se_beta[rank:, j], None)
        for j in range(k):
            rows(say, "adjustment", names[j], [f"Gap of {v}" for v in names[:rank]], alpha[j], fit.stderr_alpha[j] * wider, df)
        short_b, short_se = np.column_stack([const, gamma]), np.column_stack([fit.stderr_det_coef[:, 0], fit.stderr_gamma]) * wider
    else:
        beta = np.zeros((k, 0))
        b = np.linalg.lstsq(short, Z, rcond=None)[0]
        u = Z - short @ b
        short_b, short_se, const, gamma, alpha = b.T, np.sqrt(np.outer(np.diag(u.T @ u) / df, np.diag(np.linalg.inv(short.T @ short)))), b[0], b[1:].T, np.zeros((k, 0))
    titles = ["Constant", *(f"Change of {v} lag {i + 1}" for i in range(lags) for v in names)]
    for j in range(k):
        rows(say, "shortRun", names[j], titles, short_b[j], short_se[j], df)
    # In levels, and the errors of the responses by the delta method with slopes from complex steps.
    W = np.column_stack([y[lags:-1] @ beta, short[:, 1:]])
    G = np.column_stack([np.ones(n), W])
    Q = np.linalg.inv(G.T @ G)[1:, 1:]
    sigma = u.T @ u / df
    P = np.linalg.cholesky(sigma)

    def levels(slopes):
        Pi, Gamma = slopes[:, :rank] @ beta.T, [slopes[:, rank + k * i:rank + k * (i + 1)] for i in range(lags)]
        A = [np.eye(k) + Pi + (Gamma[0] if lags else 0)]
        for i in range(1, p):
            A.append((Gamma[i] if i < lags else 0) - Gamma[i - 1])
        return A

    def effects(A, P):
        phi = [np.eye(k)]
        for h in range(1, steps + 1):
            phi.append(sum(phi[h - i - 1] @ A[i] for i in range(min(h, p))))
        return np.array([f @ P for f in phi])

    def factor(S):
        L = np.zeros((k, k), complex)
        for j in range(k):
            L[j, j] = np.sqrt(S[j, j] - np.sum(L[j, :j] ** 2))
            for i in range(j + 1, k):
                L[i, j] = (S[i, j] - np.sum(L[i, :j] * L[j, :j])) / L[j, j]
        return L
    slopes = np.column_stack([alpha, gamma]) if d > 1 else np.zeros((k, 0))
    variance = np.zeros((steps + 1, k, k))
    gradient = {}
    for a in range(k):
        for b in range(d - 1):
            x = slopes.astype(complex)
            x[a, b] += 1e-30j
            gradient[a, b] = effects(levels(x), P).imag / 1e-30
    for (a, b), g in gradient.items():
        for (c, e), h in gradient.items():
            variance += g * h * sigma[a, c] * Q[b, e]
    pairs = [(a, b) for a in range(k) for b in range(a + 1)]
    gradient = {}
    for a, b in pairs:
        S = sigma.astype(complex)
        S[a, b] += 1e-30j
        if a != b:
            S[b, a] += 1e-30j
        gradient[a, b] = effects(levels(slopes), factor(S)).imag / 1e-30
    for a, b in pairs:
        for c, e in pairs:
            variance += gradient[a, b] * gradient[c, e] * (sigma[a, c] * sigma[b, e] + sigma[a, e] * sigma[b, c]) / n
    A = levels(slopes)
    report(say, names, y, y, const, A, effects(A, P), np.sqrt(variance), u, df, k * (1 + k * lags) + k * rank + (k - rank) * rank + k * (k + 1) // 2, rank, lags)


var("var", ["output", "prices", "interest"], 2)
var("var.automatic", ["prices", "output"], kept=12)
vecm("vecm", ["wages", "rents", "fares"], 1)
vecm("vecm.one", ["fares", "wages", "rents"], 2, 1)
vecm("vecm.none", ["fares", "rents"], 0, 0)
vecm("vecm.automatic", ["rents", "wages"])
