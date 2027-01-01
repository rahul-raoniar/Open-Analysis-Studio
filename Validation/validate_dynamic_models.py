"""Reference results from Python for regressions of time series. Prints key,value pairs.
Estimates and tests are those of statsmodels where it has them: OLS with HAC errors, SARIMAX, ARDL, the Breusch-Godfrey test and adfuller. Long-run effects
and forecast variances are written here. Usage: python3 validate_dynamic_models.py <data folder>"""
import sys
import warnings
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.diagnostic import acorr_breusch_godfrey
from statsmodels.tsa.adfvalues import mackinnonp
from statsmodels.tsa.ardl import ARDL
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller

warnings.filterwarnings("ignore")
folder = Path(sys.argv[1])
Z95 = stats.norm.ppf(0.975)
whole, series = (pd.read_csv(folder / f).sort_values("month").reset_index(drop=True) for f in ("demand.csv", "series.csv"))
demand = whole[whole.trips.notna()]


def lag(name, k):
    return name if k == 0 else f"{name} lag {k}"


def aicc(l, k, n):
    return -2 * l + 2 * k + 2 * k * (k + 1) / (n - k - 1)


class Report:
    def __init__(self, name):
        self.name = name

    def __call__(self, key, value):
        print(f"{self.name}.{key},{float(value)!r}")

    def row(self, part, name, b, se, df):
        t = stats.norm if df is None else stats.t(df)
        p = 2 * t.sf(abs(b / se))
        self(f"{part}[{name}]", b)
        self(f"{part}.se[{name}]", se)
        if p > 1e-30:
            self(f"{part}.p[{name}]", p)
        self(f"{part}.upper[{name}]", b + t.ppf(0.975) * se)

    def quality(self, l, k, n, variance):
        self("loglik", l)
        self("aicc", aicc(l, k, n))
        self("bic", -2 * l + np.log(n) * k)
        self("variance", variance)

    def regression(self, fit, season):
        n, k = fit.model.exog.shape
        self.quality(fit.llf, k + 1, n, fit.ssr / (n - k))
        lags = max(1, min(24, n // 5) if season else min(10, n // 5))
        found = acorr_breusch_godfrey(fit, nlags=lags)
        self("bg.lags", lags)
        self("bg", found[0])
        self("bg.p", found[1])

    def ahead(self, mean, variance, actual=None):
        for h in (1, 2, 6, 12):
            self(f"ahead[{h}].mean", mean[h - 1])
            self(f"ahead[{h}].upper95", mean[h - 1] + Z95 * np.sqrt(variance[h - 1]))
        if actual is not None:
            self("kept.rmse", np.sqrt(np.mean((actual - mean) ** 2)))


def split(table, value, predictors, kept):
    """The series, its predictors, and the predictors after its end, held at the last ones where they are missing."""
    d = table[table[value].notna()]
    n = len(d) - kept
    x = table[predictors].to_numpy()
    future = x[n:n + 12]
    future = np.vstack([future] + [x[-1:]] * (12 - len(future)))
    return d[value].to_numpy()[:n], x[:n], future, d[value].to_numpy()[n:] if kept else None


def newey_west(name, table, value, predictors, lags):
    put, (y, x, _, _) = Report(name), split(table, value, predictors, 0)
    used = int(4 * (len(y) / 100) ** (2 / 9)) if lags is None else lags
    plain = OLS(y, np.column_stack([np.ones(len(y)), x])).fit()
    fit = plain.get_robustcov_results("HAC", maxlags=used, use_correction=True, use_t=True)
    for i, c in enumerate(["Constant"] + predictors):
        put.row("coef", c, fit.params[i], fit.bse[i], fit.df_resid)
    put.regression(plain, table is whole)
    put("r2", plain.rsquared)
    put("lags", used)
    put("fitted[40]", plain.fittedvalues[39])


def related(name, table, value, predictors, p, q):
    """Maximum likelihood with the Kalman filter, with the variance at its best value for the other parameters."""
    put, (y, x, future, _) = Report(name), split(table, value, predictors, 0)
    X = np.column_stack([np.ones(len(y)), x])
    n, k = X.shape
    model = SARIMAX(np.zeros(n), order=(p, 0, q), trend="n")

    def parts(theta):
        u = y - X @ theta[:k]
        m = model.clone(u)
        f = m.filter(np.r_[theta[k:], 1.0])
        v, F = f.forecasts_error[0], f.forecasts_error_cov[0, 0]
        return np.sum(v ** 2 / F) / n, np.sum(np.log(F)), m

    def loss(theta):
        if np.any(np.abs(theta[k:]) >= 0.999):
            return 1e10
        s, logs, _ = parts(theta)
        return n / 2 * (np.log(2 * np.pi * s) + 1) + logs / 2

    theta = np.r_[OLS(y, X).fit().params, np.full(p, 0.4), np.full(q, 0.1)]
    for _ in range(4):
        theta = minimize(loss, theta, method="BFGS", options={"gtol": 1e-7}).x
    m = len(theta)

    def derivatives(h):
        g, H, e, f0 = np.zeros(m), np.zeros((m, m)), np.diag(h), loss(theta)
        for i in range(m):
            a, b = loss(theta + e[i]), loss(theta - e[i])
            g[i], H[i, i] = (a - b) / (2 * h[i]), (a - 2 * f0 + b) / h[i] ** 2
            for j in range(i):
                H[i, j] = H[j, i] = (loss(theta + e[i] + e[j]) - loss(theta + e[i] - e[j]) - loss(theta - e[i] + e[j]) + loss(theta - e[i] - e[j])) / (4 * h[i] * h[j])
        return np.r_[g, H.ravel()]

    step = 0.02 * np.maximum(np.abs(theta), 0.05)
    for _ in range(5):
        a, b, c = (derivatives(step / d) for d in (1, 2, 4))
        r = (16 * (4 * c - b) / 3 - (4 * b - a) / 3) / 15
        g, H = r[:m], r[m:].reshape(m, m)
        theta = theta - np.linalg.solve(H, g)
        step = 0.3 / np.sqrt(np.diag(H))
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    names = ["Mean"] + predictors + [f"AR {i + 1}" for i in range(p)] + [f"MA {i + 1}" for i in range(q)]
    for i, c in enumerate(names):
        put.row("coef", c, theta[i], se[i], None)
    s, _, state = parts(theta)
    put.quality(-loss(theta), m + 1, n, s)
    f = state.smooth(np.r_[theta[k:], s]).get_forecast(12)
    put.ahead(np.column_stack([np.ones(12), future]) @ theta[:k] + f.predicted_mean, f.var_pred_mean)
    put("fitted[40]", X[39] @ theta[:k] + state.smooth(np.r_[theta[k:], s]).fittedvalues[39])


def spread(phi, s2):
    """Forecast variances from the powers of the companion matrix."""
    A = np.zeros((len(phi), len(phi)))
    A[0] = phi
    A[1:, :-1] = np.eye(len(phi) - 1)
    return s2 * np.cumsum([np.linalg.matrix_power(A, h)[0, 0] ** 2 for h in range(12)])


def ardl(name, table, value, predictors, p, q, kept=0, search=None):
    put, (y, x, future, actual) = Report(name), split(table, value, predictors, kept)
    if search:
        found = []
        for form in product(range(1, search + 1), *[range(search + 1)] * len(predictors)):
            f = ARDL(y, form[0], x, {i: k for i, k in enumerate(form[1:])}, trend="c", hold_back=search).fit()
            found.append((aicc(f.llf, len(f.params) + 1, len(y) - search), form))
        found.sort()
        p, q = found[0][1][0], list(found[0][1][1:])
        put("tried", len(found))
        for i in range(3):
            put(f"rank[{i + 1}]", found[i][0])
    for i, k in enumerate([p] + q):
        put(f"lags[{i}]", k)
    fit = ARDL(y, p, x, {i: k for i, k in enumerate(q)}, trend="c").fit()
    n, k = fit.model._x.shape
    plain = OLS(fit.model._y, fit.model._x).fit()
    names = ["Constant"] + [lag(value, i) for i in range(1, p + 1)] + [lag(c, i) for c, m in zip(predictors, q) for i in range(m + 1)]
    b, V = plain.params, plain.cov_params()
    assert np.allclose(b, fit.params, rtol=1e-8)
    for i, c in enumerate(names):
        put.row("coef", c, b[i], np.sqrt(V[i, i]), n - k)
    put.regression(plain, table is whole)
    put("r2", plain.rsquared)
    R = np.zeros((1 + len(predictors), k))
    R[0, 1:p + 1] = 1
    at = p + 1
    for i, m in enumerate(q):
        R[i + 1, at:at + m + 1] = 1
        at += m + 1
    pull = R[0] @ b - 1
    put.row("pull", "Speed of adjustment", pull, np.sqrt(R[0] @ V @ R[0]), n - k)

    def long(b, i):
        return -(b[0] if i == 0 else R[i] @ b) / (R[0] @ b - 1)

    for i, c in enumerate(["Constant"] + predictors):
        # The delta method with derivatives by complex steps.
        g = np.array([long(b + 1e-30j * np.eye(k)[j], i).imag / 1e-30 for j in range(k)])
        put.row("long", c, long(b, i), np.sqrt(g @ V @ g), n - k)
    put("bounds", plain.f_test((R, np.r_[1.0, np.zeros(len(predictors))])).fvalue)
    mean = np.asarray(fit.forecast(12, exog=future))
    put.ahead(mean, spread(b[1:p + 1], plain.ssr / (n - k)), actual)
    put("fitted[40]", plain.fittedvalues[39 - (len(y) - n)])


def correction(name, table, value, predictors, lags, kept=0):
    put, (y, x, future, actual) = Report(name), split(table, value, predictors, kept)
    n, k = len(y), len(predictors)
    long = OLS(y, np.column_stack([np.ones(n), x])).fit()
    frame = pd.DataFrame({"y": y, **{c: x[:, i] for i, c in enumerate(predictors)}})
    change = frame.diff()

    def design(p, first):
        columns = [np.ones(n), np.r_[np.nan, long.resid[:-1]]] + [change.y.shift(i) for i in range(1, p + 1)] + [change[c].shift(i) for c in predictors for i in range(p + 1)]
        return change.y.to_numpy()[first:], np.column_stack(columns)[first:]

    if lags is None:
        most = min(4, (n - 8) // (2 * k + 3))
        scores = []
        for p in range(most + 1):
            f = OLS(*design(p, most + 1)).fit()
            scores.append(aicc(f.llf, len(f.params) + 1, n - most - 1))
        lags = int(np.argmin(scores))
    put("lags", lags)
    dy, D = design(lags, lags + 1)
    fit = OLS(dy, D).fit()
    b, df = fit.params, fit.df_resid
    names = ["Constant", "Speed of adjustment"] + [lag(f"Change of {value}", i) for i in range(1, lags + 1)] + [lag(f"Change of {c}", i) for c in predictors for i in range(lags + 1)]
    for i, c in enumerate(names):
        put.row("pull" if i == 1 else "short", c, b[i], fit.bse[i], df)
    for i, c in enumerate(["Constant"] + predictors):
        put(f"long[{c}]", long.params[i])
    put.regression(fit, table is whole)
    levels = y[lags + 1:]
    put("r2", 1 - fit.ssr / np.sum((levels - levels.mean()) ** 2))
    found = adfuller(long.resid, regression="n", autolag="AIC")
    put("adf", found[0])
    put("adf.lags", found[2])
    put("adf.p", mackinnonp(found[0], regression="c", N=k + 1))
    # Forecasts by running the two equations forward.
    Y, X = list(y), np.vstack([x, future])
    for t in range(n, n + 12):
        pull = Y[t - 1] - long.params[0] - X[t - 1] @ long.params[1:]
        row = [1, pull] + [Y[t - i] - Y[t - i - 1] for i in range(1, lags + 1)] + [X[t - i, j] - X[t - i - 1, j] for j in range(k) for i in range(lags + 1)]
        Y.append(Y[t - 1] + np.dot(row, b))
    # The effect of an error on later values, by running the equation with one error only.
    effect = [0.0] * (lags + 1) + [1.0]
    for _ in range(11):
        effect.append(effect[-1] + b[1] * effect[-1] + sum(b[1 + i] * (effect[-i] - effect[-i - 1]) for i in range(1, lags + 1)))
    put.ahead(np.array(Y[n:]), fit.ssr / df * np.cumsum(np.square(effect[lags + 1:])), actual)
    put("fitted[40]", y[38] + fit.fittedvalues[39 - lags - 1])


newey_west("neweywest", whole, "trips", ["price", "warmth"], None)
newey_west("neweywest.9", whole, "trips", ["price", "warmth"], 9)
newey_west("neweywest.0", series, "effect", ["stable"], 0)
related("related.ar", whole, "trips", ["price", "warmth"], 1, 0)
related("related.arma", series, "effect", ["stable"], 1, 1)
ardl("ardl", series, "effect", ["stable"], 1, [2])
ardl("ardl.two", whole, "trips", ["price", "warmth"], 2, [1, 0])
ardl("ardl.kept", series, "follower", ["walk"], 2, [2], kept=12)
ardl("ardl.automatic", whole, "trips", ["price", "warmth"], 0, [], search=3)
correction("correction", series, "follower", ["walk"], None)
correction("correction.0", series, "follower", ["walk"], 0)
correction("correction.two", whole, "trips", ["price", "warmth"], 2, kept=12)
