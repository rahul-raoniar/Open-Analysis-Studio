"""Checks of the section on cluster-robust standard errors in Docs/Maths.md. Needs SymPy, NumPy and statsmodels.

The scores of the rows are checked symbolically, and the covariance matrices against statsmodels.
The script fails if any check fails.
"""
import sys
import warnings

import numpy as np
import statsmodels.api as sm
import sympy as sp
from scipy import special, stats

warnings.filterwarnings("ignore")
failures = 0


def report(name, passed, note=""):
    global failures
    failures += not passed
    print(f"{'ok  ' if passed else 'FAIL'} {name}{note}")


def near(name, a, b, tolerance=1e-6):
    worst = np.max(np.abs(np.asarray(a) - b) / np.maximum(1, np.abs(b)))
    report(name, worst <= tolerance, f"   largest difference {worst:.1e}")


# The scores of a row in the index, and of NB2 in log alpha.
e, l = sp.symbols("eta lambda", real=True)
y = sp.symbols("y")
same = lambda a, b: sp.simplify(a - b) == 0
L = 1 / (1 + sp.exp(-e))
report("logit: score y - F", same(sp.diff(y * sp.log(L) + (1 - y) * sp.log(1 - L), e), y - L))
report("Poisson: score y - mu", same(sp.diff(y * e - sp.exp(e), e), y - sp.exp(e)))
a, mu = sp.exp(l), sp.exp(e)
for n in (0, 1, 4):
    ll = sum(sp.log(1 + a * k) for k in range(n)) + n * e - (n + 1 / a) * sp.log(1 + a * mu)
    report(f"NB2, y = {n}: score in the index", same(sp.diff(ll, e), (n - mu) / (1 + a * mu)))
    report(f"NB2, y = {n}: score in log alpha",
           same(sp.diff(ll, l), sum(a * k / (1 + a * k) for k in range(n)) + sp.log(1 + a * mu) / a - (1 + a * n) * mu / (1 + a * mu)))

rng = np.random.default_rng(32)
G = 24
size = rng.integers(5, 25, G)
g = np.repeat(np.arange(G), size)
n = len(g)
shared = rng.normal(0, 0.4, G)[g]
x = np.column_stack([np.ones(n), rng.normal(size=n) + shared, rng.integers(0, 2, G)[g]])
index = x @ [0.2, 0.4, -0.3] + shared
k = x.shape[1]


def sums(s):
    return np.array([s[g == j].sum(0) for j in range(G)])


def sandwich(H, s, c):
    B = np.linalg.inv(H)
    m = sums(s)
    return c * B @ (m.T @ m) @ B


small = G / (G - 1)
full = small * (n - 1) / (n - k)

y = index + rng.normal(size=n)
fit = sm.OLS(y, x).fit()
V = sandwich(x.T @ x, x * fit.resid[:, None], full)
own = fit.get_robustcov_results("cluster", groups=g, use_t=True)
near("linear: covariance, statsmodels", V, own.cov_params())
t = fit.params / np.sqrt(np.diag(V))
near("linear: p-values from t with G - 1 degrees of freedom", 2 * stats.t.sf(abs(t), G - 1), own.pvalues)
R = np.eye(k)[1:]
W = (R @ fit.params) @ np.linalg.solve(R @ V @ R.T, R @ fit.params)
near("linear: joint test F(h, G - 1)", [W / 2, stats.f.sf(W / 2, 2, G - 1)], [own.fvalue, own.f_pvalue])

options = dict(cov_type="cluster", cov_kwds=dict(groups=g))
quiet = dict(disp=0, method="newton", maxiter=200, tol=1e-12)
p = 1 / (1 + np.exp(-index))
binary = (rng.uniform(size=n) < p).astype(float)
count = rng.poisson(np.exp(index)).astype(float)
wide = rng.poisson(np.exp(index) * rng.gamma(2, 0.5, n)).astype(float)


def information(name, b):
    eta = x @ b
    if name == "logit":
        f = special.expit(eta)
        return (binary - f), f * (1 - f)
    if name == "probit":
        q = 2 * binary - 1
        m = q * np.exp(stats.norm.logpdf(eta) - stats.norm.logcdf(q * eta))
        return m, m * (m + eta)
    return count - np.exp(eta), np.exp(eta)


for name, model in (("logit", sm.Logit(binary, x)), ("probit", sm.Probit(binary, x)), ("Poisson", sm.Poisson(count, x))):
    fit = model.fit(**quiet)
    score, weight = information(name, fit.params)
    V = sandwich(x.T @ (x * weight[:, None]), x * score[:, None], small)
    other = model.fit(**quiet, **options)
    factor = (n - 1) / (n - k)
    near(f"{name}: covariance, statsmodels, whose factor is that of least squares", V * factor, other.cov_params())

# NB2 with log alpha among the parameters. statsmodels uses alpha itself, so the last row and column are divided by it.
model = sm.NegativeBinomial(wide, x)
fit = model.fit(disp=0, method="bfgs", maxiter=2000, gtol=1e-10)
other = model.fit(start_params=fit.params, disp=0, method="newton", maxiter=100, tol=1e-12, **options)
b, a = other.params[:-1], other.params[-1]
mu = np.exp(x @ b)
first = (wide - mu) / (1 + a * mu)
r = np.array([sum(a * j / (1 + a * j) for j in range(int(c))) for c in wide]) + np.log1p(a * mu) / a - (1 + a * wide) * mu / (1 + a * mu)
H = np.zeros((k + 1, k + 1))
H[:k, :k] = x.T @ (x * (mu * (1 + a * wide) / (1 + a * mu) ** 2)[:, None])
H[:k, k] = H[k, :k] = x.T @ (a * mu * (wide - mu) / (1 + a * mu) ** 2)
H[k, k] = -sum(sum(a * j / (1 + a * j) ** 2 for j in range(int(c))) for c in wide) - np.sum(mu / (1 + a * mu) - np.log1p(a * mu) / a
                                                                                              - a * mu * (wide - mu) / (1 + a * mu) ** 2)
V = sandwich(H, np.column_stack([x * first[:, None], r]), small)
T = np.diag([1] * k + [1 / a])
scaled = T @ other.cov_params() @ T
factors = {"(n-1)/(n-k)": (n - 1) / (n - k), "(n-1)/(n-k-1)": (n - 1) / (n - k - 1)}
best = min(factors, key=lambda f: np.max(abs(V * factors[f] - scaled)))
near(f"NB2: covariance with log alpha, statsmodels with the factor {best}", V * factors[best], scaled, 1e-5)

# Special cases.
s = x * (y - x @ np.linalg.lstsq(x, y, rcond=None)[0])[:, None]
near("the scores of all clusters add up to zero", s.sum(0), 0 * s.sum(0), 1e-9)
g_old, g, G = g, np.arange(n), n
near("one row in each cluster: White's errors with n/(n - k)", sandwich(x.T @ x, s, n / (n - 1) * (n - 1) / (n - k)),
     sm.OLS(y, x).fit(cov_type="HC1").cov_params())
g, G = g_old, 24
few = g % 3
z = np.column_stack([x, rng.normal(size=(n, 3))])
u = z * (y - z @ np.linalg.lstsq(z, y, rcond=None)[0])[:, None]
m = np.array([u[few == j].sum(0) for j in range(3)])
report("rank of the covariance with 3 clusters and 6 coefficients is 2", np.linalg.matrix_rank(m.T @ m, tol=1e-8 * np.linalg.norm(m) ** 2) == 2)
print(f"{failures} failed")
sys.exit(failures > 0)
