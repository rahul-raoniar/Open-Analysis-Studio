"""Reference results from Python for the time series tests, with all rows and with the first 40 months. Prints key,value pairs.

Where statsmodels or SciPy has the test, its own function is used. The others follow their published formulas.
Usage: validate_series.py <data folder>
"""
import sys
import warnings

import numpy as np
import pandas as pd
import scipy.stats as st
import statsmodels.api as sm
from scipy.integrate import quad
from scipy.optimize import brentq
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.stats.stattools import durbin_watson
from statsmodels.tsa.adfvalues import mackinnonp
from statsmodels.tsa.stattools import adfuller, coint, grangercausalitytests, kpss

warnings.filterwarnings("ignore")
whole = pd.read_csv(sys.argv[1] + "/series.csv").sort_values("month")


def sides(low, high):
    return {"two.sided": min(1, 2 * min(low, high)), "less": low, "greater": high}


def terms(n, trend):
    return np.column_stack([np.ones(n)] + ([np.arange(1, n + 1)] if trend else []))


def phillips_perron(x, lags, trend):
    """Phillips & Perron (1988), in the form of Hamilton (1994), equation 17.6.12."""
    y, z = x[1:], np.column_stack([terms(len(x) - 1, trend), x[:-1]])
    fit, n = sm.OLS(y, z).fit(), len(y)
    e, g0 = fit.resid, fit.ssr / n
    long = g0 + 2 * sum((1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n for k in range(1, lags + 1))
    t = (fit.params[-1] - 1) / fit.bse[-1]
    return (g0 / long) ** 0.5 * t - (long - g0) / (2 * long**0.5) * n * fit.bse[-1] / fit.mse_resid**0.5


def tails(d, n):
    """P(D < d) and P(D > d) for independent normal values, by inverting the moment generating function (Rice 1980).

    The path crosses the real axis between 0 and the first pole, so that small chances keep their digits.
    """
    diff, m = np.diff(np.eye(n), axis=0), np.eye(n) - 1 / n
    weights = np.sort(np.linalg.eigvalsh(m @ diff.T @ diff @ m))[1:] - d

    def above(w):
        c = brentq(lambda c: (w / (1 - 2 * w * c)).sum() - 1 / c, 1e-9 / w.max(), (0.5 - 1e-12) / w.max(), xtol=1e-15)
        k = lambda s: -np.log(1 - 2 * w * s).sum() / 2 - np.log(s)
        top = k(complex(c)).real
        width = ((2 * w**2 / (1 - 2 * w * c) ** 2).sum() + 1 / c**2) ** -0.5
        f = lambda y: np.exp(k(complex(c, y)) - top).real
        parts = [quad(f, a * width, b * width, epsabs=0 if a < 2 else 1e-12 * width, epsrel=1e-11, limit=400)[0] for a, b in [(0, 2), (2, 6), (6, 20), (20, 200), (200, 1e4), (1e4, 1e6)]]
        return np.exp(top) * sum(parts) / np.pi

    # The smaller chance is calculated, and the other one is the rest.
    if weights.sum() > 0:
        p = above(-weights)
        return p, 1 - p
    p = above(weights)
    return 1 - p, p


for size, d in {"all": whole, "small": whole[whole["month"] <= 40]}.items():
    n = len(d)

    def show(test, values, word="two.sided"):
        """values: (statistic, degrees of freedom, p) for each line"""
        for i, (value, df, p) in enumerate(values):
            print(f"series.{size}.{test}[{word}].stat{i},{float(value)!r}")
            for j, v in enumerate(df):
                print(f"series.{size}.{test}[{word}].df{i}.{j + 1},{float(v)!r}")
            if p is not None:
                print(f"series.{size}.{test}[{word}].p{i},{float(p)!r}")

    def est(test, *values):
        for i, v in enumerate(values):
            print(f"series.{size}.{test}.est{i},{float(v)!r}")

    short = lambda rows: int(4 * (rows / 100) ** 0.25)
    for v in ["walk", "stable", "rising", "bursts", "count"]:
        x = d[v].to_numpy(float)
        if v != "count":
            for trend in [False, True]:
                kind = "ct" if trend else "c"
                for lags in [None, 0, 3]:
                    name = f"{v}.{'auto' if lags is None else lags}{'.trend' if trend else ''}"
                    r = adfuller(x, regression=kind, autolag="AIC") if lags is None else adfuller(x, lags, kind, None)
                    show(f"dickeyFuller.{name}", [(r[0], (), r[1])])
                    est(f"dickeyFuller.{name}", r[2])
                    used = short(n - 1) if lags is None else lags
                    t = phillips_perron(x, used, trend)
                    show(f"phillipsPerron.{name}", [(t, (), mackinnonp(t, kind, 1))])
                    est(f"phillipsPerron.{name}", used)
                    used = short(n) if lags is None else lags
                    r = kpss(x, kind, used)
                    show(f"kpss.{name}", [(r[0], (), r[1])])
                    est(f"kpss.{name}", used)
            e = x - x.mean()
            dw = durbin_watson(e)
            low, high = tails(dw, n)
            for word, p in sides(high, low).items():
                show(f"durbinWatson.{v}.auto", [(dw, (), p)], word)
            est(f"durbinWatson.{v}.auto", sm.tsa.acf(x, nlags=1, fft=False)[1])
            up = x > np.median(x)
            m, k, runs = up.sum(), (~up).sum(), 1 + (up[1:] != up[:-1]).sum()
            z = (runs - 1 - 2 * m * k / n) / (2 * m * k * (2 * m * k - n) / (n**2 * (n - 1))) ** 0.5
            show(f"runs.{v}.auto", [(z, (), 2 * st.norm.sf(abs(z))), (runs, (), None)])
            for lags in [1, 5]:
                r = acorr_ljungbox(x, [lags]).iloc[0]
                show(f"ljungBox.{v}.{lags}", [(r["lb_stat"], (lags,), r["lb_pvalue"])])
                r = het_arch(e, lags)
                show(f"archEffect.{v}.{lags}", [(r[0], (lags,), r[1])])
        t = np.arange(n)
        s = np.sign(np.subtract.outer(x, x))[np.tril_indices(n, -1)].sum()
        ties = np.unique(x, return_counts=True)[1]
        z = (s - np.sign(s)) / ((n * (n - 1) * (2 * n + 5) - (ties * (ties - 1) * (2 * ties + 5)).sum()) / 18) ** 0.5
        for word, p in sides(st.norm.cdf(z), st.norm.sf(z)).items():
            show(f"mannKendall.{v}.auto", [(z, (), p), (s, (), None)], word)
        est(f"mannKendall.{v}.auto", st.theilslopes(x, t).slope, st.kendalltau(x, t).statistic)
        u = np.array([np.sign(np.subtract.outer(x[k:], x[:k])).sum() for k in range(1, n)])
        big = np.abs(u).max()
        show(f"pettitt.{v}.auto", [(big, (), min(1, 2 * np.exp(-6 * big**2 / (n**3 + n**2))))])
        est(f"pettitt.{v}.auto", np.abs(u).argmax() + 1)

    for a, b in [("walk", "follower"), ("stable", "effect"), ("rising", "walk")]:
        for lags in [1, 3]:
            f = [grangercausalitytests(d[[y, x]], [lags], verbose=False)[lags][0]["ssr_ftest"] for x, y in [(a, b), (b, a)]]
            show(f"granger.{a}.{b}.{lags}", [(r[0], (r[3], r[2]), r[1]) for r in f])
        for trend in [False, True]:
            kind = "ct" if trend else "c"
            z = np.column_stack([terms(n, trend), d[a]])
            fit = sm.OLS(d[b].to_numpy(), z).fit()
            for lags in [None, 1]:
                r = coint(d[b], d[a], trend=kind, maxlag=lags, autolag="aic" if lags is None else None)
                used = adfuller(fit.resid, lags, "n", "AIC" if lags is None else None)[2]
                name = f"cointegration.{b}.{a}.{'auto' if lags is None else lags}{'.trend' if trend else ''}"
                show(name, [(r[0], (), r[1])])
                est(name, fit.params[-1], used)
