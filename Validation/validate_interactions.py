"""Reference results from Python for models with interactions and with standard errors for related rows. Prints key,value pairs.

statsmodels fits the models. The average effects follow (258) to (263) in Docs/Maths.md, written here with whole matrices,
where the app goes row by row. The covariance for related rows is that of statsmodels, without its factor for the number of coefficients
in models that are not linear.
"""
import sys
from itertools import product as pairs_of

import numpy as np
import pandas as pd
import scipy.stats as st
import statsmodels.api as sm
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from statsmodels.discrete.discrete_model import NegativeBinomial


def logistic(z):
    p = expit(z)
    f = p * (1 - p)
    return p, f, f * (1 - 2 * p), f * (1 - 6 * f)


# The mean and its first three derivatives in the index.
links = {
    "linear": lambda z: (z, 1 + 0 * z, 0 * z, 0 * z),
    "logit": logistic,
    "probit": lambda z: (st.norm.cdf(z), st.norm.pdf(z), -z * st.norm.pdf(z), (z**2 - 1) * st.norm.pdf(z)),
    "poisson": lambda z: (np.exp(z),) * 4,
    "negativeBinomial": lambda z: (np.exp(z),) * 4,
}


def report(name, outcome, variables, references, products, at, exposure=None, cluster=None):
    family, file = name.split(".")
    data = pd.read_csv(f"{sys.argv[1]}/{file}.csv", keep_default_na=False, na_values=["NA", ""])
    data = data.dropna(subset=[outcome, *variables] + ([exposure] if exposure else []))
    y, n = (data[outcome] == "Yes" if data[outcome].dtype == object else data[outcome]).to_numpy(float), len(data)
    offset = np.log(data[exposure].to_numpy(float)) if exposure else np.zeros(n)

    def put(key, value):
        print(f"{name}.{key},{float(value):.17g}")

    # Every column is known by the variables and categories it multiplies.
    levels = {v: [None] if v not in references else [l for l in sorted(set(data[v])) if l != references[v]] for v in variables}
    columns = [()] + [((v, l),) for v in variables for l in levels[v]]
    columns += [((a, l), (b, m)) for a, b in products for l, m in pairs_of(levels[a], levels[b])]

    def label(column):
        if not column:
            return "Constant"
        own = [l for _, l in column if l is not None]
        return ":".join(v for v, _ in column) + ("=" + ":".join(own) if own else "")

    def value(rows, v, l):
        return rows[v].to_numpy(float) if l is None else (rows[v] == l).to_numpy(float)

    def design(rows, without=()):
        """The matrix, or its derivative in the numeric variables named in `without`."""
        out = []
        for column in columns:
            inside = [v for v, _ in column]
            part = np.ones(len(rows)) * all(v in inside for v in without)
            for v, l in column:
                if v not in without:
                    part = part * value(rows, v, l)
            out.append(part)
        return np.column_stack(out)

    X = design(data)

    def fit(x, **errors):
        if family == "linear":
            return sm.OLS(y, x).fit(**errors)
        # Columns of very different size make Newton's method stop early, so they are scaled and the estimates scaled back.
        if family == "negativeBinomial":
            model = NegativeBinomial(y, x, offset=offset)
            start = np.append(sm.GLM(y, x, sm.families.Poisson(), offset=offset).fit(tol=1e-12).params, 0.3)
            return model.fit(start_params=start, method="newton", tol=1e-14, maxiter=200, disp=False, **errors)
        model = {"logit": sm.Logit, "probit": sm.Probit}[family](y, x) if family != "poisson" else sm.Poisson(y, x, offset=offset)
        return model.fit(method="newton", tol=1e-14, maxiter=200, disp=False, **errors)

    size = np.sqrt((X**2).mean(axis=0))
    k = len(columns)
    full = fit(X / size)
    b = full.params[:k] / size
    everything = full.cov_params()
    if cluster:
        G = data[cluster].nunique()
        related = fit(X / size, cov_type="cluster", cov_kwds={"groups": pd.factorize(data[cluster])[0]})
        everything = related.cov_params() * (1 if family == "linear" else (n - len(full.params)) / (n - 1))
    V = everything[:k, :k] / np.outer(size, size)
    se, stat = np.sqrt(np.diag(V)), b / np.sqrt(np.diag(V))
    isLinear, df = family == "linear", n - k
    t = st.t(G - 1) if cluster else st.t(df) if isLinear else st.norm

    def wald(own):
        """The test of several coefficients with clusters, and its p-value."""
        s = b[own] @ np.linalg.solve(V[np.ix_(own, own)], b[own]) / len(own)
        return s, st.f.sf(s, len(own), G - 1)

    null = fit(X[:, :1])
    count = k + (family in ("linear", "negativeBinomial"))
    put("n", n)
    put("loglik", full.llf)
    put("loglik.null", null.llf)
    put("aic", 2 * count - 2 * full.llf)
    put("bic", np.log(n) * count - 2 * full.llf)
    index = X @ b + offset
    F = links[family]
    if isLinear:
        if not cluster:
            put("overall.stat", full.fvalue)
            put("overall.p", full.f_pvalue)
        put("r2", full.rsquared)
        put("adj.r2", full.rsquared_adj)
        put("sigma", np.sqrt(full.scale))
    else:
        if not cluster:
            put("overall.stat", 2 * (full.llf - null.llf))
            put("overall.p", st.chi2.sf(2 * (full.llf - null.llf), k - 1))
        put("pseudo.r2", 1 - full.llf / null.llf)
    if cluster:
        for key, v in zip(("stat", "p"), wald(list(range(1, k)))):
            put(f"overall.{key}", v)
    if family in ("logit", "probit"):
        put("auc", roc_auc_score(y, np.round(F(index)[0], 12)))
    if family == "poisson":
        put("pearson", np.sum((y - np.exp(index)) ** 2 / np.exp(index)) / df)
        for c in range(4):
            put(f"count.share[{c}]", st.poisson.pmf(c, np.exp(index)).mean())
    if family == "negativeBinomial":
        alpha = full.params[k]
        for c in range(4):
            put(f"count.share[{c}]", st.nbinom.pmf(c, 1 / alpha, 1 / (1 + alpha * np.exp(index))).mean())
        # The app works with log α, so its limits are those of the logarithm.
        error, z = np.sqrt(everything[k, k]), t.ppf(0.975)
        put("extra[overdispersion]", alpha)
        put("extra.se[overdispersion]", error)
        put("extra.lower[overdispersion]", alpha * np.exp(-z * error / alpha))
        put("extra.upper[overdispersion]", alpha * np.exp(z * error / alpha))
        ratio = 2 * (full.llf - sm.Poisson(y, X / size, offset=offset).fit(method="newton", tol=1e-14, maxiter=200, disp=False).llf)
        if not cluster:
            put("extra.stat", ratio)
            put("extra.p", st.chi2.sf(ratio, 1) / 2)
    limit = t.ppf(0.975)
    for j, column in enumerate(columns):
        put(f"coef[{label(column)}]", b[j])
        put(f"se[{label(column)}]", se[j])
        put(f"stat[{label(column)}]", stat[j])
        put(f"p[{label(column)}]", 2 * t.sf(abs(stat[j])))
        put(f"lower[{label(column)}]", b[j] - limit * se[j])
        put(f"upper[{label(column)}]", b[j] + limit * se[j])

    # Each variable goes with its products.
    tests = [(v, [j for j, c in enumerate(columns) if v in [a for a, _ in c]]) for v in variables]
    tests += [(":".join(p), [j for j, c in enumerate(columns) if [a for a, _ in c] == list(p)]) for p in products]
    for v, own in tests:
        reduced = None if cluster else fit(np.delete(X / size, own, axis=1))
        if cluster:
            s, p = wald(own)
        elif isLinear:
            s, p, _ = full.compare_f_test(reduced)
        else:
            s = 2 * (full.llf - reduced.llf)
            p = st.chi2.sf(s, len(own))
        put(f"test.stat[{v}]", s)
        put(f"test.p[{v}]", p)
    R = np.corrcoef(X[:, 1:], rowvar=False)
    for v in variables:
        if not any(v in p for p in products):
            own = [j - 1 for j, c in enumerate(columns) if c and c[0][0] == v]
            rest = [j for j in range(k - 1) if j not in own]
            logs = [np.linalg.slogdet(R[np.ix_(i, i)])[1] for i in (own, rest, range(k - 1))]
            put(f"vif[{v}]", np.exp((logs[0] + logs[1] - logs[2]) / len(own)))

    def effect(column):
        """Average and gradient over all rows, for the effect of a variable or of two together."""
        numbers, categories = [v for v, l in column if l is None], [(v, l) for v, l in column if l is not None]
        total, gradient = 0, 0
        for state in pairs_of((1, 0), repeat=len(categories)):
            rows = data.assign(**{v: l if on else references[v] for (v, l), on in zip(categories, state)})
            x, sign = design(rows), (-1) ** state.count(0)
            f0, f1, f2, f3 = F(x @ b + offset)
            if not numbers:
                m, J = f0, f1[:, None] * x
            elif len(numbers) == 1:
                d = design(rows, numbers)
                m, J = f1 * (d @ b), (f2 * (d @ b))[:, None] * x + f1[:, None] * d
            else:
                d, e, r = design(rows, numbers[:1]), design(rows, numbers[1:]), design(rows, numbers)
                p, q = d @ b, e @ b
                m = f1 * (r @ b) + f2 * p * q
                J = (f2 * (r @ b) + f3 * p * q)[:, None] * x + f1[:, None] * r + (f2 * q)[:, None] * d + (f2 * p)[:, None] * e
            total, gradient = total + sign * m.mean(), gradient + sign * J.mean(axis=0)
        return total, np.sqrt(gradient @ V @ gradient)

    for column in columns[1:]:
        for key, v in zip(("ame", "ame.se"), effect(column)):
            put(f"{key}[{label(column)}]", v)
    x0 = design(pd.DataFrame([at]))[0]
    e, s = x0 @ b + (np.log(2) if exposure else 0), np.sqrt(x0 @ V @ x0)
    put("predict", F(e)[0])
    put("predict.lower", F(e - limit * s)[0])
    put("predict.upper", F(e + limit * s)[0])
    if isLinear and not cluster:
        wide = limit * np.sqrt(s**2 + full.scale)
        put("predict.new.lower", e - wide)
        put("predict.new.upper", e + wide)


report("linear.speeds", "speed85", ["speed_limit", "lane_width", "heavy_share", "road_type", "median"], {"road_type": "Rural", "median": "No"},
       [("speed_limit", "heavy_share"), ("lane_width", "median"), ("road_type", "median")],
       {"speed_limit": 80, "lane_width": 3.5, "heavy_share": 10, "road_type": "Urban", "median": "Yes"})
for family in ["logit", "probit"]:
    report(f"{family}.crashes", "injury", ["speed_limit", "aadt", "lighting", "helmet", "vehicles"], {"lighting": "Daylight", "helmet": "No"},
           [("speed_limit", "aadt"), ("helmet", "speed_limit"), ("lighting", "helmet")],
           {"speed_limit": 70, "aadt": 9000, "lighting": "Dark - unlit", "helmet": "Yes", "vehicles": 2})
for family in ["poisson", "negativeBinomial"]:
    report(f"{family}.segments", "crashes", ["aadt_thousands", "curvature", "surface", "shoulder"], {"surface": "Dry", "shoulder": "No"},
           [("aadt_thousands", "curvature"), ("curvature", "surface"), ("surface", "shoulder")],
           {"aadt_thousands": 8, "curvature": 2, "surface": "Wet", "shoulder": "Yes"}, exposure="length_km")
for family in ["linear", "logit", "probit", "poisson", "negativeBinomial"]:
    isCount = family in ("poisson", "negativeBinomial")
    report(f"{family}.routes", "traffic_thousands" if family == "linear" else "crashes" if isCount else "speeding", ["curvature", "surface", "median"],
           {"surface": "Good", "median": "No"}, [("curvature", "median")], {"curvature": 2, "surface": "Poor", "median": "Yes"},
           exposure="length_km" if isCount else None, cluster="route")
