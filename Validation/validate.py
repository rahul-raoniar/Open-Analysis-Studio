"""Reference results from Python (openpyxl, NumPy, SciPy, statsmodels). Prints key,value pairs."""
import datetime as dt
import os
import sys

import numpy as np
import openpyxl
import scipy.linalg
import scipy.stats as st
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score
from statsmodels.stats.outliers_influence import variance_inflation_factor


def out(key, value):
    print(f"{key},{float(value):.17g}")


def load(name):
    sheet = openpyxl.load_workbook(os.path.join(sys.argv[1], name), data_only=True).worksheets[0]
    rows = list(sheet.iter_rows(values_only=True))
    return {name: [None if v == "NA" else v for v in col] for name, col in zip(rows[0], zip(*rows[1:]))}


d = load("crashes.xlsx")

# Data summary
out("data.rows", len(d["crash_id"]))
for name, col in d.items():
    present = [v for v in col if v is not None]
    out(f"data.{name}.missing", len(col) - len(present))
    if isinstance(present[0], dt.datetime):
        out(f"data.{name}.sum", sum((v - dt.datetime(1899, 12, 30)).days for v in present))
    elif isinstance(present[0], str):
        for level in sorted(set(present)):
            out(f"data.{name}.n[{level}]", present.count(level))
    else:
        out(f"data.{name}.mean", np.mean(present))
        out(f"data.{name}.sd", np.std(present, ddof=1))

# Matrix layer
h = np.array([[1 / (i + j + 1) for j in range(6)] for i in range(6)])
inv, ev, ch = np.linalg.inv(h), np.linalg.eigvalsh(h), np.linalg.cholesky(h)
for i in range(6):
    out(f"matrix.eigenvalue[{i + 1}]", ev[i])
    out(f"matrix.cholesky[{i + 1};{i + 1}]", ch[i, i])
    out(f"matrix.inverse[{i + 1};{i + 1}]", inv[i, i])
i = np.arange(1, 21)
X = np.column_stack([(i / 10) ** j for j in range(6)])
y = np.sin(i) + i / 10
q, r = np.linalg.qr(X)
b = scipy.linalg.solve_triangular(r, q.T @ y)
ri = scipy.linalg.solve_triangular(r, np.eye(6))
for j in range(6):
    out(f"matrix.leastsquares.coef[{j}]", b[j])
    out(f"matrix.leastsquares.xtxinv[{j}]", (ri @ ri.T)[j, j])



# Models
def report(name, data, outcome, variables, refs, at, model=None):
    def put(key, value):
        out(f"{name}.{key}", np.asarray(value).item())

    use = [k for k in range(len(data[outcome])) if all(data[v][k] is not None for v in [outcome, *variables])]
    y = np.array([data[outcome][k] for k in use], float)
    labels, blocks, cols, x0 = ["Constant"], {}, [np.ones(len(use))], [1.0]
    for v in variables:
        values = [data[v][k] for k in use]
        start = len(cols)
        if v in refs:
            for level in sorted(set(values) - {refs[v]}):
                labels.append(f"{v}={level}")
                cols.append(np.array([u == level for u in values], float))
                x0.append(float(at[v] == level))
        else:
            labels.append(v)
            cols.append(np.array(values, float))
            x0.append(at[v])
        blocks[v] = list(range(start, len(cols)))
    X, x0, n = np.column_stack(cols), np.array(x0, float), len(use)

    def estimate(matrix):
        if model is None:
            return sm.OLS(y, matrix).fit()
        return model(y, matrix).fit(method="newton", tol=1e-14, maxiter=200, disp=False)

    fit = estimate(X)
    put("n", fit.nobs)
    put("loglik", fit.llf)
    if model is None:
        # statsmodels does not count the error variance as a parameter; R and the app do.
        put("loglik.null", estimate(X[:, :1]).llf)
        put("aic", fit.aic + 2)
        put("bic", fit.bic + np.log(n))
        put("overall.stat", fit.fvalue)
        put("overall.p", fit.f_pvalue)
        put("r2", fit.rsquared)
        put("adj.r2", fit.rsquared_adj)
        put("sigma", np.sqrt(fit.scale))
    else:
        put("loglik.null", fit.llnull)
        put("aic", fit.aic)
        put("bic", fit.bic)
        put("overall.stat", fit.llr)
        put("overall.p", fit.llr_pvalue)
        put("pseudo.r2", fit.prsquared)
        put("auc", roc_auc_score(y, fit.predict()))
    ci = fit.conf_int(0.05)
    for j, label in enumerate(labels):
        put(f"coef[{label}]", fit.params[j])
        put(f"se[{label}]", fit.bse[j])
        put(f"stat[{label}]", fit.tvalues[j])
        put(f"p[{label}]", fit.pvalues[j])
        put(f"lower[{label}]", ci[j][0])
        put(f"upper[{label}]", ci[j][1])

    R = np.corrcoef(X[:, 1:], rowvar=False)
    for v, own in blocks.items():
        reduced = estimate(np.delete(X, own, axis=1))
        if model is None:
            stat, p, _ = fit.compare_f_test(reduced)
        else:
            stat = 2 * (fit.llf - reduced.llf)
            p = st.chi2.sf(stat, len(own))
        put(f"test.stat[{v}]", stat)
        put(f"test.p[{v}]", p)
        if len(own) == 1:
            put(f"vif[{v}]", variance_inflation_factor(X, own[0]))
        else:
            o = [j - 1 for j in own]
            rest = [j for j in range(R.shape[0]) if j not in o]
            det = np.linalg.det
            put(f"vif[{v}]", (det(R[np.ix_(o, o)]) * det(R[np.ix_(rest, rest)]) / det(R)) ** (1 / len(o)))

    if model is not None:
        # get_margeff handles numeric variables and single dummies. It would leave the other
        # categories switched on for a variable with several, so those are done here.
        effects = fit.get_margeff(at="overall", dummy=True)
        cdf, pdf = fit.model.cdf, fit.model.pdf
        for v, own in blocks.items():
            for j in own:
                if len(own) == 1:
                    ame, se = effects.margeff[j - 1], effects.margeff_se[j - 1]
                else:
                    off, on = X.copy(), X.copy()
                    off[:, own], on[:, own] = 0, 0
                    on[:, j] = 1
                    b = fit.params
                    ame = np.mean(cdf(on @ b) - cdf(off @ b))
                    J = np.mean(pdf(on @ b)[:, None] * on - pdf(off @ b)[:, None] * off, axis=0)
                    se = np.sqrt(J @ fit.cov_params() @ J)
                put(f"ame[{labels[j]}]", ame)
                put(f"ame.se[{labels[j]}]", se)
        e, s = x0 @ fit.params, st.norm.ppf(0.975) * np.sqrt(x0 @ fit.cov_params() @ x0)
        put("predict", fit.predict(x0[None, :]))
        put("predict.lower", cdf(e - s))
        put("predict.upper", cdf(e + s))
    else:
        frame = fit.get_prediction(x0[None, :]).summary_frame(alpha=0.05)
        put("predict", frame["mean"][0])
        put("predict.lower", frame["mean_ci_lower"][0])
        put("predict.upper", frame["mean_ci_upper"][0])
        put("predict.new.lower", frame["obs_ci_lower"][0])
        put("predict.new.upper", frame["obs_ci_upper"][0])


report("linear.speeds", load("speeds.xlsx"), "speed85",
       ["speed_limit", "lane_width", "heavy_share", "road_type", "median"],
       {"road_type": "Rural", "median": "No"},
       {"speed_limit": 80, "lane_width": 3.5, "heavy_share": 10, "road_type": "Urban", "median": "Yes"})
longley = load("longley.xlsx")
report("linear.longley", longley, "Employed", [v for v in longley if v != "Employed"], {},
       {v: longley[v][15] for v in longley})
for name, model in (("logit", sm.Logit), ("probit", sm.Probit)):
    report(f"{name}.injury", d, "injury", ["speed_limit", "aadt", "lane_width", "lighting", "helmet"],
           {"lighting": "Daylight", "helmet": "No"},
           {"speed_limit": 80, "aadt": 20000, "lane_width": 3.5, "lighting": "Dark - unlit", "helmet": "Yes"}, model)
