"""Checks of the section on interrupted time series in Docs/Maths.md. Needs SymPy, NumPy and statsmodels.

The effects and their derivatives are checked symbolically, and the estimates against statsmodels.
The script fails if any check fails.
"""
import sys
import warnings

import numpy as np
import statsmodels.api as sm
import sympy as sp
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")
failures = 0


def report(name, passed, note=""):
    global failures
    failures += not passed
    print(f"{'ok  ' if passed else 'FAIL'} {name}{note}")


def near(name, a, b, tolerance=1e-6):
    worst = np.max(np.abs(np.asarray(a) - b) / np.maximum(1, np.abs(b)))
    report(name, worst <= tolerance, f"   largest difference {worst:.1e}")


same = lambda a, b: sp.simplify(a - b) == 0
b0, b1, b2, b3, t, T0, h, H = sp.symbols("b0 b1 b2 b3 t T0 h H", real=True)
after, before = b0 + b1 * t + b2 + b3 * (t - T0), b0 + b1 * t
effect = b2 + b3 * h
report("effect h steps after the start", same((after - before).subs(t, T0 + h), effect))
report("slope after the start", same(sp.diff(after, t), b1 + b3))
report("other coding, t times D: level at the start is b2 + b3 T0", same(b2 + b3 * (t - T0), (b2 - b3 * T0) + b3 * t))
j = sp.symbols("j", integer=True)
m = sp.symbols("m", integer=True, positive=True)
report("average effect over m times", same(sp.summation(b2 + b3 * j, (j, 0, m - 1)) / m, b2 + b3 * (m - 1) / 2))
p = (b0, b1, b2, b3)
without = before.subs(t, T0 + h)
share = effect / without
for v, z0, z1 in zip(p, (1, T0 + h, 0, 0), (0, 0, 1, h)):
    report(f"change in per cent: derivative in {v}", same(sp.diff(share, v), (z1 - share * z0) / without))
report("change in per cent of a logarithm", same(sp.exp(after - before) - 1, sp.exp(b2 + b3 * (t - T0)) - 1))

rng = np.random.default_rng(34)


def errors(n, rho, k=1):
    e = np.zeros((n + 50, k))
    shock = rng.normal(size=(n + 50, k))
    for i in range(1, n + 50):
        e[i] = rho * e[i - 1] + shock[i]
    return e[50:]


n, start, L = 60, 33, 3
time = np.arange(1, n + 1)
D = (time >= start).astype(float)
X = np.column_stack([np.ones(n), time, D, (time - start) * D])


def newey_west(X, u, L):
    n, k = X.shape
    s = X * u[:, None]
    M = s.T @ s
    for j in range(1, L + 1):
        C = s[j:].T @ s[:-j]
        M += (1 - j / (L + 1)) * (C + C.T)
    B = np.linalg.inv(X.T @ X)
    return n / (n - k) * B @ M @ B


y = X @ [20, 0.1, -2, -0.15] + errors(n, 0.4)[:, 0]
fit = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds=dict(maxlags=L, use_correction=True))
b = np.linalg.lstsq(X, y, rcond=None)[0]
V = newey_west(X, y - X @ b, L)
near("Newey-West covariance, statsmodels", V, fit.cov_params())
for h in (0, 12):
    c = np.array([0, 0, 1, h])
    test = fit.t_test(c)
    near(f"effect after {h} steps and its standard error, statsmodels", [c @ b, np.sqrt(c @ V @ c)], [test.effect[0], test.sd[0, 0]])

# A transition period: an indicator for each of its times does the same as leaving them out.
gone = np.isin(time, (33, 34, 35))
start = 36
D = (time >= start).astype(float)
X2 = np.column_stack([np.ones(n), time, D, (time - start) * D])
Z = np.column_stack([X2] + [(time == k).astype(float) for k in (33, 34, 35)])
near("transition indicators give the coefficients without these times", np.linalg.lstsq(Z, y, rcond=None)[0][:4], np.linalg.lstsq(X2[~gone], y[~gone], rcond=None)[0])
near("  and their residuals are zero", (y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0])[gone], np.zeros(3), 1e-10)

# A comparison series.
noise = errors(n, 0.4, 2) @ np.linalg.cholesky([[1, 0.6], [0.6, 1]]).T
one, zero = X @ [25, 0.1, -2, -0.1] + noise[:, 0], X @ [20, 0.05, 0.5, 0] + noise[:, 1]
d = one - zero
c1, c0, cd = (np.linalg.lstsq(X, s, rcond=None)[0] for s in (one, zero, d))
near("difference of the series: difference of the coefficients", cd, c1 - c0)
both = np.vstack([np.hstack([X, 0 * X]), np.hstack([X, X])])
near("  which are b4 to b7 of Linden (2015), eq. (3)", np.linalg.lstsq(both, np.concatenate([zero, one]), rcond=None)[0][4:], cd)
u1, u0 = one - X @ c1, zero - X @ c0
alone = newey_west(X, u1, L) + newey_west(X, u0, L)
s1, s0, W = X * u1[:, None], X * u0[:, None], 0
for j in range(L + 1):
    C = s1[j:].T @ s0[:n - j] + (s1[:n - j].T @ s0[j:] if j else 0)
    W = W + (1 - j / (L + 1)) * C
B = np.linalg.inv(X.T @ X)
cross = n / (n - 4) * B @ W @ B
near("  Newey-West covariance: the two alone less the part they share", newey_west(X, u1 - u0, L), alone - cross - cross.T)

# Autoregressive errors: generalized least squares at the estimates.
model = SARIMAX(y, exog=X, order=(1, 0, 0), trend=None)
fit = model.fit(disp=0, method="bfgs", gtol=1e-9, maxiter=500, cov_type="oim")
rho, s2 = fit.params[4:]
S = rho ** np.abs(np.subtract.outer(time, time)) / (1 - rho ** 2)
I = X.T @ np.linalg.solve(S, X)
near("AR(1) errors: coefficients by generalized least squares", np.linalg.solve(I, X.T @ np.linalg.solve(S, y)), fit.params[:4], 1e-5)
print("     standard errors, generalized least squares:", np.sqrt(np.diag(s2 * np.linalg.inv(I))).round(5))
print("     standard errors, curvature of the likelihood:", fit.bse[:4].round(5))
print(f"{failures} failed")
sys.exit(failures > 0)
