"""Reference results from Python for difference-in-differences. Prints key,value pairs.

statsmodels fits the models on a matrix made here, with its covariance for related rows, of which the factor for the number of coefficients is
set as in (278). The errors of average effects come from the formulas of (276) with whole matrices.
"""
import sys

import numpy as np
import pandas as pd
import scipy.stats as st
import statsmodels.api as sm
from scipy.special import expit
from statsmodels.discrete.discrete_model import NegativeBinomial

everything = pd.read_csv(f"{sys.argv[1]}/zones.csv", keep_default_na=False)
links = {
    "linear": lambda z: (z, 1 + 0 * z), "logit": lambda z: (expit(z), expit(z) * expit(-z)), "probit": lambda z: (st.norm.cdf(z), st.norm.pdf(z)),
    "poisson": lambda z: (np.exp(z), np.exp(z)), "negativeBinomial": lambda z: (np.exp(z), np.exp(z)),
}


def report(name, family, outcome, more=(), periods=False, zones=False, cluster="zone", exposure=None):
    def put(key, value):
        if np.isfinite(value):
            print(f"{name}.{key},{float(value):.17g}")

    d = everything[everything[outcome] != ""].copy()
    d["y"] = (d[outcome] == "yes").astype(float) if outcome == "injury" else d[outcome].astype(float)
    if zones and family == "poisson":
        d = d[d.groupby("zone")["y"].transform("sum") > 0]
    y, n = d["y"].to_numpy(), len(d)
    t, a = (d["cameras"] == "yes").to_numpy(float), (d["period"] == "after").to_numpy(float)
    q = np.searchsorted(np.sort(everything["quarter"].unique()), d["quarter"]) + 1
    w = d[exposure].to_numpy(float) if exposure else np.ones(n)
    offset = np.log(w)
    is_count, mean = family in ("poisson", "negativeBinomial"), links[family]

    def levels(values):
        return [(values == v).astype(float) for v in sorted(set(values))[1:]]

    def estimate(leads, periods):
        x = [t * a, *leads, np.ones(n)] + ([] if zones else [t]) + (levels(q) if periods else [a]) + [d[v].to_numpy(float) for v in more]
        kept = len(x)
        x = np.column_stack(x + (levels(d["zone"].to_numpy()) if zones else []))
        # One size for all columns, for the optimizer.
        size = np.abs(x).max(axis=0)
        z = x / size
        if family == "linear":
            m = sm.OLS(y, z).fit()
        elif family == "negativeBinomial":
            first = sm.Poisson(y, z, offset=offset).fit(disp=0)
            m = NegativeBinomial(y, z, offset=offset).fit(start_params=[*first.params, 0.3], method="bfgs", gtol=1e-5, maxiter=5000, disp=0)
            m = NegativeBinomial(y, z, offset=offset).fit(start_params=m.params, method="newton", maxiter=50, tol=1e-12, disp=0)
        else:
            model = {"logit": lambda: sm.Logit(y, z), "probit": lambda: sm.Probit(y, z), "poisson": lambda: sm.Poisson(y, z, offset=offset)}[family]()
            m = model.fit(method="newton", maxiter=200, tol=1e-13, disp=0)
        scale = np.append(size, 1) if family == "negativeBinomial" else size
        if cluster == "none":
            v, df = m.cov_params(), m.df_resid if family == "linear" else np.inf
        else:
            groups = np.unique(d[cluster], return_inverse=True)[1]
            count = groups.max() + 1
            s = z * m.resid.reshape(-1, 1) if family == "linear" else m.model.score_obs(m.params)
            h = np.linalg.inv(z.T @ z) if family == "linear" else -np.linalg.inv(m.model.hessian(m.params))
            sums = np.vstack([s[groups == g].sum(axis=0) for g in range(count)])
            v, df = count / (count - 1) * h @ (sums.T @ sums) @ h, count - 1
            if family == "linear":
                v = v * (n - 1) / (n - kept)
        return x, m.params / scale, v / np.outer(scale, scale), m.llf, df

    def show(key, value, error, df, turn=None):
        low, high = value - st.t.ppf(0.975, df) * error, value + st.t.ppf(0.975, df) * error
        put(key, turn(value) if turn else value)
        put(key + ".se", error * (turn(value) if turn else 1))
        put(key + ".p", 2 * st.t.sf(abs(value / error), df))
        put(key + ".lower", turn(low) if turn else low)
        put(key + ".upper", turn(high) if turn else high)

    x, b, v, _, df = estimate([], periods)
    k = x.shape[1]
    show("coefficient", b[0], np.sqrt(v[0, 0]), df)
    place = 1 + (0 if zones else 1) + (9 if periods else 1) + 1
    for i, m in enumerate(more):
        put(f"se[{m}]", np.sqrt(v[place + i, place + i]))
    on, zero = t * a == 1, x.copy()
    zero[:, 0] = 0
    shift = offset if is_count else 0
    with_it, without = mean(x @ b[:k] + shift), mean(zero @ b[:k] + shift)
    gradient = np.zeros(len(b))
    gradient[:k] = (with_it[1][on] @ x[on] - without[1][on] @ zero[on]) / on.sum()
    show("effect", (with_it[0] - without[0])[on].mean(), np.sqrt(gradient @ v @ gradient), df)
    if is_count:
        show("ratio", b[0], np.sqrt(v[0, 0]), df, np.exp)
    put("expected", without[0][on].mean())

    def rate(values, own):
        return values[own].sum() / w[own].sum()

    for i in (0, 1):
        for j in (0, 1):
            own = (t == i) & (a == j)
            put(f"rows[{i}{j}]", own.sum())
            put(f"mean[{i}{j}]", rate(y, own))
    for p in (1, 7, 10):
        put(f"treated[{p}]", rate(y, (q == p) & (t == 1)))
        put(f"others[{p}]", rate(y, (q == p) & (t == 0)))
        if p > 6:
            put(f"expected[{p}]", rate(without[0], (q == p) & on))

    # The gap between the groups before the start, (279) and (280).
    _, b, v, _, df = estimate([t * np.minimum(q - 6, 0)], True)
    show("trend", b[1], np.sqrt(v[1, 1]), df)
    _, b, v, value, df = estimate([t * (q == p) for p in range(1, 6)], True)
    if np.isfinite(df):
        f = b[1:6] @ np.linalg.solve(v[1:6, 1:6], b[1:6]) / 5
        put("gap", f)
        put("gap.p", st.f.sf(f, 5, df))
    else:
        chi = 2 * (value - estimate([], True)[3])
        put("gap", chi)
        put("gap.p", st.chi2.sf(chi, 5))


report("linear", "linear", "speed", ["traffic"])
report("linear.simple", "linear", "speed")
report("linear.both", "linear", "speed", ["traffic"], periods=True, zones=True)
report("linear.district", "linear", "speed", ["traffic"], zones=True, cluster="district")
report("linear.independent", "linear", "speed", ["traffic"], periods=True, cluster="none")
report("logit", "logit", "injury", ["traffic"], periods=True)
report("probit", "probit", "injury", ["traffic"])
report("poisson", "poisson", "crashes", ["traffic"], exposure="length")
report("poisson.both", "poisson", "crashes", ["traffic"], periods=True, zones=True)
report("poisson.independent", "poisson", "crashes", cluster="none", exposure="length")
report("negativeBinomial", "negativeBinomial", "crashes", ["traffic"], periods=True, exposure="length")
