"""Reference results from Python for the time series models. Prints key,value pairs.
The likelihoods are those of statsmodels: SARIMAX (Kalman filter) for the differenced series, and ETSModel. Forecast variances are written here from
the effects of each later error. Usage: python3 validate_series_models.py <data folder>"""
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")
folder = Path(sys.argv[1])
Z80, Z95 = stats.norm.ppf(0.9), stats.norm.ppf(0.975)


def table(name):
    return pd.read_csv(folder / name).sort_values("month").reset_index(drop=True)


whole, series = table("demand.csv"), table("series.csv")
later, demand = whole[whole.sales.isna()], whole[whole.sales.notna()]


def derivatives(f, x, step):
    """Gradient and Hessian by central differences with Richardson's extrapolation."""
    n, f0 = len(x), f(x)
    def once(h):
        g, H, e = np.zeros(n), np.zeros((n, n)), np.diag(h)
        up, down = [f(x + e[i]) for i in range(n)], [f(x - e[i]) for i in range(n)]
        for i in range(n):
            g[i], H[i, i] = (up[i] - down[i]) / (2 * h[i]), (up[i] - 2 * f0 + down[i]) / h[i] ** 2
            for j in range(i):
                H[i, j] = H[j, i] = (f(x + e[i] + e[j]) - f(x + e[i] - e[j]) - f(x - e[i] + e[j]) + f(x - e[i] - e[j])) / (4 * h[i] * h[j])
        return np.concatenate([g, H.ravel()])
    a, b, c = (once(step / k) for k in (1, 2, 4))
    r = (16 * (4 * c - b) / 3 - (4 * b - a) / 3) / 15
    return r[:n], r[n:].reshape(n, n)


def polish(f, x):
    step = np.maximum(1e-3, 1e-3 * np.abs(x))
    for _ in range(2):
        H = derivatives(f, x, step)[1]
        step = 0.08 / np.sqrt(np.maximum(-np.diag(H), 1e-12))
    for _ in range(5):
        g, H = derivatives(f, x, step)
        move = np.linalg.solve(H, g)
        x = x - move
        if np.max(np.abs(move) / step) < 1e-9:
            break
    return x, H


def common(put, y, l, k, n, v, mean, sd, fit, res, lags, m, back, kept):
    raw, q, u = back(y), back(fit), res[~np.isnan(res)]
    ok = ~np.isnan(q)
    e = (raw - q)[ok]
    naive = np.mean(np.abs(raw[m:] - raw[:-m]))
    for key, x in dict(loglik=l, aic=2 * k - 2 * l, aicc=2 * k - 2 * l + 2 * k * (k + 1) / (n - k - 1), bic=np.log(n) * k - 2 * l, variance=v).items():
        put(key, x)
    for h in (1, 2, 6, 12, 13, 24):
        if h <= len(mean):
            a, s = mean[h - 1], sd[h - 1]
            put(f"ahead[{h}].mean", back(a)), put(f"ahead[{h}].lower80", back(a - Z80 * s)), put(f"ahead[{h}].upper95", back(a + Z95 * s))
    for t in (30, 31, 100):
        put(f"fitted[{t}]", q[t - 1]), put(f"residual[{t}]", res[t - 1])
    L = max(lags + 3, min(2 * m if m > 1 else 10, len(u) // 5))
    box = acorr_ljungbox(u, [L], model_df=lags)
    put("box", box.lb_stat.iloc[0]), put("box.p", box.lb_pvalue.iloc[0])
    put("rmse", np.sqrt(np.mean(e**2))), put("mae", np.mean(np.abs(e))), put("mape", np.mean(np.abs(e / raw[ok]))), put("mase", np.mean(np.abs(e)) / naive)
    if kept is not None:
        put("kept.rmse", np.sqrt(np.mean((kept - back(mean)) ** 2))), put("kept.mase", np.mean(np.abs(kept - back(mean))) / naive)


def arima(name, y, o, s=(0, 0, 0), m=12, constant=False, x=None, future=None, log=False, kept=0, season=12):
    lines, h, held = [], 24, None
    def put(key, v):
        if np.isfinite(v): lines.append(f"arima.{name}.{key},{v:.17g}")
    y = np.asarray(y, float)
    if kept: y, held, h = y[:-kept], y[-kept:], kept
    back = np.exp if log else (lambda v: v)
    if log: y = np.log(y)
    n, d, (p, _, q), (P, _, Q) = len(y), o[1] + s[1], o, s
    X = np.zeros((n + h, 0))
    if x is not None:
        X = np.vstack([x, future]); X = np.vstack([X, np.repeat(X[-1:], n + h - len(X), 0)])
    if constant: X = np.column_stack([np.ones(n + h) if d == 0 else np.arange(1, n + h + 1), X])
    def difference(v):
        for lag in [1] * o[1] + [m] * s[1]: v = v[lag:] - v[:-lag]
        return v
    w, W, lost, k, c = difference(y), difference(X[:n]), o[1] + m * s[1], p + q + P + Q, X.shape[1]
    model = SARIMAX(w, exog=W if c else None, order=(p, 0, q), seasonal_order=(P, 0, Q, m if P + Q else 0), enforce_stationarity=True, enforce_invertibility=False, concentrate_scale=True, tolerance=0)
    # statsmodels puts the coefficients first.
    def order(v): return np.concatenate([v[k:], v[:k]])
    def outside(v):
        roots = [np.roots(np.r_[1, -v[:p]])] + [np.roots(np.r_[1, -v[p + q:p + q + P]])]
        return any(len(r) and np.max(np.abs(r)) >= 1 for r in roots)
    def f(v): return -np.inf if outside(v) else model.loglike(order(v))
    est, V = np.zeros(0), None
    if k + c:
        first = np.linalg.lstsq(W, w, rcond=None)[0] if c else np.zeros(0)
        runs = [minimize(lambda v: -f(v) if np.isfinite(f(v)) else 1e10, np.r_[np.full(p, a), np.full(q, b), np.full(P, a), np.full(Q, b), first], method="Nelder-Mead", options=dict(maxiter=6000, maxfev=6000, xatol=1e-5, fatol=1e-8, adaptive=True)) for a, b in ((0.1, 0.1), (0.3, -0.5))]
        est = min(runs, key=lambda r: r.fun).x
        # The same likelihood with the root of a moving average outside the unit circle.
        for i in [p] * (q == 1) + [p + q + P] * (Q == 1):
            if abs(est[i]) > 1: est[i] = 1 / est[i]
        est, H = polish(f, est)
        V = np.linalg.inv(-H)
    result = model.smooth(order(est)) if k + c else model.smooth(np.zeros(0))
    r = result.filter_results
    v, l = r.scale, result.llf
    F, e = r.forecasts_error_cov[0, 0] / v, r.forecasts_error[0]
    u = e / np.sqrt(F)
    assert abs(np.mean(u**2) / v - 1) < 1e-9
    b = est[k:]
    # The later differences from the model itself, and the effect of each later error on every later level.
    z = list(result.forecast(h, exog=difference(X)[len(w):] if c else None)); full = np.r_[y, np.zeros(h)]
    weights = np.ones(1)
    for lag in [1] * o[1] + [m] * s[1]: weights = np.convolve(weights, np.r_[1, np.zeros(lag - 1), -1])
    for j in range(h): full[n + j] = z[j] - sum(weights[i] * full[n + j - i] for i in range(1, len(weights)))
    unit = np.zeros((h, h))
    T, R, S, Z = r.transition[..., 0], r.selection[..., 0], r.state_cov[..., 0] / v, r.design[0, :, 0]
    A = r.predicted_state_cov[..., -1] / v
    for i in range(h):
        B = A.copy()
        for j in range(i, h):
            unit[i, j] = unit[j, i] = Z @ B @ Z
            B = T @ B
        A = T @ A @ T.T + R @ S @ R.T
    D = np.eye(h)
    for i in range(h):
        for g in range(1, min(i, len(weights) - 1) + 1): D[i, i - g] = weights[g]
    B = np.linalg.inv(D); sd = np.sqrt(v * np.diag(B @ unit @ B.T))
    names = [f"AR {i + 1}" for i in range(p)] + [f"MA {i + 1}" for i in range(q)] + [f"Seasonal AR {i + 1}" for i in range(P)] + [f"Seasonal MA {i + 1}" for i in range(Q)] + (["Drift" if d else "Mean"] if constant else []) + (list(x.columns) if x is not None else [])
    for i, label in enumerate(names):
        se = np.sqrt(V[i, i]); put(f"coef[{label}]", est[i]), put(f"se[{label}]", se)
        tail = 2 * stats.norm.sf(abs(est[i] / se))
        if tail > 1e-30: put(f"p[{label}]", tail)
    blank = np.full(lost, np.nan)
    common(put, y, l, len(est) + 1, len(w), v, full[n:], sd, np.r_[blank, y[lost:] - e], np.r_[blank, u], k, season, back, held)
    return lines


def smoothing(name, y, error, trend, season, damped=False, m=12, data_season=12):
    lines = []
    def put(key, v): lines.append(f"smoothing.{name}.{key},{v:.17g}")
    y, h, T, S = np.asarray(y, float), 24, trend is not None, season is not None
    if not S: m = 1
    model = ETSModel(y, error=error, trend=trend, seasonal=season, damped_trend=damped, seasonal_periods=m if S else None, initialization_method="estimated")
    q, total = 1 + T + S + damped, m if season == "mul" else 0
    def full(x):
        """Parameters in the order of statsmodels: smoothing, level, trend, and the seasonal figures from the latest to the earliest."""
        a, i, p = x[0], 1, [x[0]]
        if T: p.append(x[i] * a); i += 1
        if S: p.append(x[i] * (1 - a)); i += 1
        if damped: p.append(x[i]); i += 1
        p += list(x[i:i + 1 + T]); i += 1 + T
        # statsmodels lets the slope start one damping later than here.
        if S: s = np.r_[x[i:], total - np.sum(x[i:])]; p += list(s[::-1])
        return np.array(p)
    def f(x):
        try: v = model.loglike(full(x))
        except Exception: return -1e10
        return v if np.isfinite(v) else -1e10
    slope = (y[-1] - y[0]) / len(y) if T else 0
    if S:
        t = pd.Series(y).rolling(m + 1, center=True).apply(lambda w: (w.sum() - (w.iloc[0] + w.iloc[-1]) / 2) / m).values; r = y / t if season == "mul" else y - t
        figures = np.array([np.nanmean(r[i::m]) for i in range(m)]); figures = figures / figures.mean() if season == "mul" else figures - figures.mean()
    first = np.r_[np.mean(y[:max(4, m)]) - slope * max(4, m) / 2, [slope] if T else [], figures[:-1] if S else []]
    size = np.r_[np.ones(q), np.maximum(np.abs(first), 0.05)]
    limits = [(0, 1)] * (1 + T + S) + ([(0.8, 0.98)] if damped else []); bounds = [(a / s, b / s) for (a, b), s in zip(limits, size)] + [(None, None)] * len(first)
    best = None
    for a in (0.1, 0.5, 0.9):
        for c in (0, 0.05, 0.5):
            x = np.r_[a, np.full(T + S, c), [0.9] if damped else [], first] / size
            for _ in range(4):
                r = minimize(lambda v: -f(v * size), x, method="L-BFGS-B", bounds=bounds, options=dict(maxiter=3000, maxfun=100000, ftol=1e-15, gtol=1e-9)); x = r.x
            if best is None or r.fun < best.fun: best = r
    x = best.x * size
    held = np.array([x[i] - limits[i][0] < 1e-5 or limits[i][1] - x[i] < 1e-5 for i in range(q)] + [False] * len(first))
    for i in range(q):
        if held[i]: x[i] = limits[i][0] if x[i] - limits[i][0] < 0.1 else limits[i][1]
    def g(v): z = x.copy(); z[~held] = v; return model.loglike(full(z))
    x[~held] = polish(g, x[~held])[0]
    p = full(x); l = model.loglike(p); r = model.smooth(p); n = len(y)
    assert l > -best.fun - 1e-7
    a, b, c, phi = p[0], p[1] if T else 0, p[1 + T] if S else 0, p[q - 1] if damped else 1
    fit = np.asarray(r.fittedvalues); e = y / fit - 1 if error == "mul" else y - fit; v = np.mean(e**2)
    mean = np.asarray(r.forecast(h)); w = np.cumsum(phi ** np.arange(1, h + 1))
    k = np.arange(1, h + 1); effect = a + b * w + c * (S & (k % m == 0))
    if season != "mul":
        square = np.zeros(h)
        for i in range(h): square[i] = mean[i] ** 2 + v * sum(effect[j] ** 2 * (square[i - 1 - j] if error == "mul" else 1) for j in range(i))
        sd = np.sqrt((1 + v) * square - mean**2) if error == "mul" else np.sqrt(square - mean**2 + v)
    else:
        # Exact moments by integrating over every error with three points, which is exact for powers up to five.
        nodes, chances = np.array([-np.sqrt(3), 0, np.sqrt(3)]) * np.sqrt(v), np.array([1, 4, 1]) / 6
        state = r.states; level = np.asarray(r.level)[-1]; slope_end = np.asarray(r.slope)[-1] if T else 0
        seasonal = np.asarray(r.season)[-m:]  # the oldest first, which is the next to be used
        u = np.array([level, slope_end]); vec = np.outer(seasonal, u).ravel(); M = np.outer(vec, vec); mu = vec; sd = np.zeros(h)
        H = np.zeros(2 * m); H[0], H[1] = 1, phi if T else 0
        def step(err):
            U = np.array([[1 + a * err, phi * (1 + a * err)], [b * err, phi * (1 + b * err)]]) if T else np.array([[1 + a * err, 0], [0, 0]])
            Zs = np.roll(np.eye(m), 1, axis=1); Zs[-1] = 0; Zs[-1, 0] = 1 + c * err
            return np.kron(Zs, U)
        steps = [step(t) for t in nodes]
        for i in range(h):
            sd[i] = np.sqrt((1 + v) * (H @ M @ H) - (H @ mu) ** 2)
            M, mu = sum(g * s @ M @ s.T for g, s in zip(chances, steps)), sum(g * s @ mu for g, s in zip(chances, steps))
    names = ["α (level)"] + ["β (slope)"] * T + ["γ (season)"] * S + ["φ (damping)"] * damped + ["First level"] + ["First slope"] * T + [f"Season {i + 1}" for i in range(m if S else 0)]
    if S: p = np.r_[p[:-m], p[-m:][::-1]]
    for label, value in zip(names, p): put(f"coef[{label}]", value)
    common(put, y, l, len(x) + 1, n, v, mean, sd, fit, e, 0, data_season, lambda v: v, None)
    return lines


both = ["price", "warmth"]
JOBS = [
    (arima, ("ar", series.stable, (1, 0, 0)), dict(constant=True, season=1)), (arima, ("arma", series.effect, (2, 0, 1)), dict(constant=True, season=1)),
    (arima, ("drift", series.walk, (0, 1, 1)), dict(constant=True, season=1)), (arima, ("walk", series.walk, (0, 1, 0)), dict(season=1)),
    (arima, ("seasonal", demand.sales, (0, 1, 1), (0, 1, 1)), {}), (arima, ("airline", demand.sales, (1, 1, 1), (1, 1, 0)), dict(log=True, kept=12)),
    (arima, ("predictors", demand.trips, (1, 0, 0)), dict(constant=True, x=demand[both], future=later[both])),
    (arima, ("predictors.difference", demand.trips, (1, 1, 1)), dict(constant=True, x=demand[both], future=later[both])),
    (smoothing, ("ANN", series.walk, "add", None, None), dict(data_season=1)), (smoothing, ("MNN", series.walk, "mul", None, None), dict(data_season=1)),
    (smoothing, ("AAN", series.walk, "add", "add", None), dict(data_season=1)), (smoothing, ("MAdN", demand.sales, "mul", "add", None, True), {}),
    (smoothing, ("ANA", demand.sales, "add", None, "add"), {}), (smoothing, ("AAdA", demand.sales, "add", "add", "add", True), {}),
    (smoothing, ("MAA", demand.sales, "mul", "add", "add"), {}), (smoothing, ("MNM", demand.sales, "mul", None, "mul"), {}), (smoothing, ("MAdM", demand.sales, "mul", "add", "mul", True), {}), (smoothing, ("MAM", demand.sales, "mul", "add", "mul"), {}),
]


def run(job):
    f, a, k = job
    return f(*a, **k)


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as pool:
        for lines in pool.map(run, JOBS):
            print("\n".join(lines))
