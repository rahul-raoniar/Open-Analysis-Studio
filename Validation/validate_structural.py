"""Reference results from Python for structural time series models: the exact diffuse filter and smoother of statsmodels, with the matrices set up here
and the highest point found from derivatives by complex steps. Usage: python validate_structural.py <data folder>"""
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.statespace.mlemodel import MLEModel

warnings.filterwarnings("ignore")
folder = Path(sys.argv[1])
z95, z80 = stats.norm.ppf(0.975), stats.norm.ppf(0.9)


class Structural(MLEModel):
    def __init__(self, y, x, trend, m, changing):
        self.slope, self.m, r = trend != "level", m, x.shape[1]
        self.s0 = 1 + self.slope
        self.e0 = self.s0 + m - 1
        q = self.e0 + r
        self.moved = ([] if trend == "smooth" else [0]) + ([1] if self.slope else []) + ([self.s0] if m > 1 else []) + (list(range(self.e0, q)) if changing else [])
        super().__init__(y, k_states=q, k_posdef=len(self.moved), initialization="diffuse")
        self.ssm.use_exact_diffuse = True
        T = np.eye(q)
        if self.slope:
            T[0, 1] = 1
        if m > 1:
            T[self.s0:self.e0, self.s0:self.e0] = np.eye(m - 1, k=-1)
            T[self.s0, self.s0:self.e0] = -1
        self["transition"] = T
        self["selection"] = np.eye(q)[:, self.moved]
        self["design"] = self.weights(x)

    def weights(self, x):
        Z = np.zeros((1, self.k_states, len(x)))
        Z[0, 0] = 1
        if self.m > 1:
            Z[0, self.s0] = 1
        Z[0, self.e0:] = x.T
        return Z

    @property
    def start_params(self):
        return np.ones(1 + len(self.moved))

    def update(self, params, **kw):
        p = super().update(params, **kw)
        self["obs_cov", 0, 0] = p[0] ** 2
        self["state_cov"] = np.diag(p[1:] ** 2)


def model(name, file, value, trend, m=1, x=(), changing=False, kept=0):
    d = pd.read_csv(folder / file).sort_values("month")
    lines = []
    say = lambda key, v: lines.append(f"{name}.{key},{float(v):.15g}")
    n = int(d[value].notna().sum()) - kept
    H = kept or 12
    whole = d[value].to_numpy(float)
    y, X = whole[:n], d[list(x)].to_numpy(float).reshape(len(d), len(x))
    scale, size = np.std(np.diff(y)), np.sqrt((X[:n] ** 2).mean(axis=0))
    mod = Structural((y - y.mean()) / scale, X[:n] / size, trend, m, changing)
    e0, s0, moved = mod.e0, mod.s0, mod.moved
    unit = np.array([scale / size[i - e0] if i >= e0 else scale for i in range(mod.k_states)])
    score = lambda s: np.array([mod.loglike(s + 1e-20j * np.eye(len(s))[i], transformed=True, complex_step=True).imag / 1e-20 for i in range(len(s))])
    best = None
    for a in (0.15, 0.6):
        for b in (0.08, 0.5):
            for c in (0.01, 0.1):
                o = optimize.minimize(lambda s: -mod.loglike(s), [a] + [b if i == 0 else 2 * c if i >= e0 else c for i in moved], jac=lambda s: -score(s), method="BFGS", options={"gtol": 1e-7})
                if best is None or o.fun < best.fun:
                    best = o
    s = np.abs(best.x)
    s[s < 1e-3] = 0
    free = np.flatnonzero(s)

    def hess(s):
        def slope(j, h):
            e = np.zeros(len(s))
            e[j] = h
            return (score(s + e) - score(s - e))[free] / (2 * h)
        G = np.array([(4 * slope(j, 5e-4 * s[j]) - slope(j, 1e-3 * s[j])) / 3 for j in free])
        return (G + G.T) / 2

    for _ in range(6):
        s[free] -= np.linalg.solve(hess(s), score(s)[free])
    se = np.full(len(s), np.nan)
    se[free] = np.sqrt(np.diag(np.linalg.inv(-hess(s))))
    f = mod.smooth(s)
    state, var = f.smoothed_state, np.einsum("iit->it", f.smoothed_state_cov)
    at = lambda i, t: (state[i, t] * unit[i] + (y.mean() if i == 0 else 0), np.sqrt(var[i, t]) * unit[i])

    def row(part, title, b, e, test=False, upper=None):
        say(f"{part}[{title}]", b)
        if np.isfinite(e):
            say(f"{part}.se[{title}]", e)
            p = 2 * stats.norm.sf(abs(b / e))
            if test and p > 1e-30:
                say(f"{part}.p[{title}]", p)
            say(f"{part}.upper[{title}]", b + z95 * e if upper is None else upper)

    for j, v in enumerate(x):
        row("regression", v, *at(e0 + j, n - 1), test=True)
    row("finish", "Level", *at(0, n - 1))
    if mod.slope:
        row("finish", "Slope", *at(1, n - 1))
    if m > 1:
        row("finish", "Season", *at(s0, n - 1))
    titles = ["Irregular part"] + ["Level" if i == 0 else "Slope" if mod.slope and i == 1 else f"Coefficient of {x[i - e0]}" if i >= e0 else "Season" for i in moved]
    for i, title in enumerate(titles):
        u = scale if i == 0 else unit[moved[i - 1]]
        row("deviation", title, s[i] * u, se[i] * u, upper=s[i] * u * np.exp(z95 * se[i] / s[i]) if s[i] else 0)
    q, k = mod.k_states, len(s)
    np_ = q + k
    ll = f.llf - (n - q) * np.log(scale) - np.log(size).sum()
    say("loglik", ll)
    say("aicc", -2 * ll + 2 * np_ + 2 * np_ * (np_ + 1) / (n - np_ - 1))
    say("bic", -2 * ll + np.log(n) * np_)
    r = (f.forecasts_error[0] / np.sqrt(f.forecasts_error_cov[0, 0]))[q:]
    L = max(k + 2, min(2 * m, len(r) // 5) if m > 1 else min(10, len(r) // 5))
    test = acorr_ljungbox(r, lags=[L], model_df=k - 1)
    say("ljung", test.lb_stat.iloc[0])
    say("ljung.p", test.lb_pvalue.iloc[0])
    for t in (20, 60, n):
        for label, i in [("level", 0)] + ([("slope", 1)] if mod.slope else []) + ([("season", s0)] if m > 1 else []) + ([(f"coefficient[{v}]", e0 + j) for j, v in enumerate(x)] if changing else []):
            b, e = at(i, t - 1)
            say(f"{label}.{t}", b)
            say(f"{label}.upper.{t}", b + z95 * e)
    a, P, T, R = f.predicted_state[:, -1], f.predicted_state_cov[..., -1], mod["transition"], mod["selection"]
    # The app keeps the last known values of a predictor that has none later.
    later = np.array([X[min(n + h, len(X) - 1)] for h in range(H)]).reshape(H, len(x)) / (size if len(x) else 1)
    Z, mean, dev = mod.weights(later)[0], [], []
    for h in range(H):
        mean.append(y.mean() + scale * Z[:, h] @ a)
        dev.append(scale * np.sqrt(Z[:, h] @ P @ Z[:, h] + s[0] ** 2))
        a, P = T @ a, T @ P @ T.T + R @ np.diag(s[1:] ** 2) @ R.T
    for h in (1, 2, 6, 12):
        say(f"ahead[{h}].mean", mean[h - 1])
        say(f"ahead[{h}].lower80", mean[h - 1] - z80 * dev[h - 1])
        say(f"ahead[{h}].upper95", mean[h - 1] + z95 * dev[h - 1])
    if kept:
        say("kept.rmse", np.sqrt(np.mean((whole[n:n + kept] - mean) ** 2)))
    say("fitted[40]", y.mean() + scale * f.forecasts[0, 39])
    return lines


work = [("level", "series.csv", "stable", "level"), ("level.effect", "series.csv", "effect", "level", 1, ("stable",)), ("trend", "series.csv", "walk", "slope"),
        ("trend.changing", "series.csv", "effect", "level", 1, ("stable", "walk"), True), ("seasonal", "demand.csv", "sales", "slope", 12, (), False, 12),
        ("seasonal.smooth", "demand.csv", "trips", "smooth", 12, ("price",))]
if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        for job in [pool.submit(model, *w) for w in work]:
            print("\n".join(job.result()))
