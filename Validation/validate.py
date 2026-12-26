"""Reference results from Python (openpyxl, NumPy, SciPy, statsmodels). Prints key,value pairs."""
import datetime as dt
import os
import contextlib
import sys
import tempfile
import traceback

import numpy as np
import openpyxl
import scipy.linalg
import scipy.optimize
import scipy.special
import scipy.stats as st
import statsmodels.api as sm
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.duration.survfunc import SurvfuncRight
from statsmodels.miscmodels.ordinal_model import OrderedModel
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

# Descriptive statistics
for file in ["crashes", "segments", "incidents", "intersections", "longley"]:
    for name, col in load(f"{file}.xlsx").items():
        x, key = [v for v in col if v is not None], f"describe.{file}.{name}"
        if isinstance(x[0], dt.datetime):
            continue
        if isinstance(x[0], str):
            for level in sorted(set(x)):
                out(f"{key}.n[{level}]", x.count(level))
            continue
        out(f"{key}.n", len(x))
        out(f"{key}.mean", np.mean(x))
        out(f"{key}.sd", np.std(x, ddof=1))
        for label, q in zip(["min", "q1", "median", "q3", "max"], np.percentile(x, [0, 25, 50, 75, 100])):
            out(f"{key}.{label}", q)
        out(f"{key}.skewness", st.skew(np.array(x, float)))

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
        put("auc", roc_auc_score(y, np.round(fit.predict(), 12)))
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
    # Few distinct values, so that many rows share a probability.
    report(f"{name}.ties", d, "injury", ["speed_limit", "helmet", "severity"],
           {"helmet": "No", "severity": "Fatal"},
           {"speed_limit": 80, "helmet": "Yes", "severity": "Serious"}, model)


# ---- Maximum likelihood models beyond OLS, logit and probit ----
# Estimates, log-likelihoods and covariances come from statsmodels wherever it has the model.
CRIT = st.norm.ppf(0.975)


class Prepared:
    """The complete rows and the design matrix, with the constant first."""

    def __init__(self, data, needed, variables, refs):
        names = [*needed, *variables]
        use = [k for k in range(len(data[names[0]])) if all(data[v][k] is not None for v in names)]
        self.data = {v: np.array([data[v][k] for k in use]) for v in names}
        self.variables, self.refs, self.n = variables, refs, len(use)
        self.labels, self.blocks, cols = ["Constant"], {}, [np.ones(len(use))]
        self.levels = {}
        for v in variables:
            start = len(cols)
            if v in refs:
                self.levels[v] = sorted(set(self.data[v]) - {refs[v]})
                for level in self.levels[v]:
                    self.labels.append(f"{v}={level}")
                    cols.append((self.data[v] == level).astype(float))
            else:
                self.labels.append(v)
                cols.append(self.data[v].astype(float))
            self.blocks[v] = list(range(start, len(cols)))
        self.X = np.column_stack(cols)

    def row(self, at):
        x = [1.0]
        for v in self.variables:
            x += [float(at[v] == level) for level in self.levels[v]] if v in self.refs else [at[v]]
        return np.array(x)


def coefficients(name, labels, b, se):
    for label, value, s in zip(labels, b, se):
        z = value / s
        for key, number in (("coef", value), ("se", s), ("stat", z), ("p", 2 * st.norm.sf(abs(z))),
                            ("lower", value - CRIT * s), ("upper", value + CRIT * s)):
            out(f"{name}.{key}[{label}]", number)


def ml_report(name, m, fit, labels=None, pseudo=True):
    """fit(X) returns (parameters, covariance, log-likelihood); X has the constant first."""
    labels = labels or m.labels
    p, V, value = fit(m.X)
    null = fit(m.X[:, :1])[2]
    slopes = sum(not label.endswith("Constant") for label in labels)
    per_column = slopes / (len(m.labels) - 1)
    for key, number in (("n", m.n), ("loglik", value), ("loglik.null", null), ("aic", 2 * len(p) - 2 * value),
                        ("bic", np.log(m.n) * len(p) - 2 * value), ("overall.stat", 2 * (value - null)),
                        ("overall.p", st.chi2.sf(2 * (value - null), slopes))):
        out(f"{name}.{key}", number)
    if pseudo:
        out(f"{name}.pseudo.r2", 1 - value / null)
    coefficients(name, labels, p, np.sqrt(np.diag(V)))
    R, det = np.corrcoef(m.X[:, 1:], rowvar=False), np.linalg.det
    for v, own in m.blocks.items():
        g = 2 * (value - fit(np.delete(m.X, own, axis=1))[2])
        out(f"{name}.test.stat[{v}]", g)
        out(f"{name}.test.p[{v}]", st.chi2.sf(g, per_column * len(own)))
        o = [j - 1 for j in own]
        rest = [j for j in range(R.shape[0]) if j not in o]
        out(f"{name}.vif[{v}]", (det(R[np.ix_(o, o)]) * det(R[np.ix_(rest, rest)]) / det(R)) ** (1 / len(o)))
    return p, V, value


def jacobian(f, p, V):
    """Sixth-order central differences, in steps of a tenth of a standard error."""
    columns = []
    for j, s in enumerate(np.sqrt(np.diag(V))):
        h = np.zeros(len(p))
        h[j] = 0.1 * s
        d = [np.asarray(f(p + k * h)) - np.asarray(f(p - k * h)) for k in (1, 2, 3)]
        columns.append((45 * d[0] - 9 * d[1] + d[2]) / (60 * h[j]))
    return np.array(columns).T


def delta(f, p, V):
    J = np.atleast_2d(jacobian(f, p, V))
    return np.sqrt(np.diag(J @ V @ J.T))


def newton(loglike, t, se):
    """Finishes with Newton steps and returns the covariance, by numerical differentiation
    (Richardson-extrapolated) in steps measured by `se`, rough standard errors."""
    E = np.diag(se)

    def rich(a):
        return (16 * (4 * a(0.25) - a(0.5)) / 3 - (4 * a(0.5) - a(1)) / 3) / 15

    def derivatives(t):
        g, H = np.zeros(len(t)), np.zeros((len(t), len(t)))
        for a in range(len(t)):
            g[a] = rich(lambda r: (loglike(t + 0.1 * r * E[a]) - loglike(t - 0.1 * r * E[a])) / (0.2 * r * se[a]))
            for b in range(a + 1):
                def second(r):
                    u, v = 0.2 * r * E[a], 0.2 * r * E[b]
                    return (loglike(t + u + v) - loglike(t + u - v) - loglike(t - u + v)
                            + loglike(t - u - v)) / (0.16 * r * r * se[a] * se[b])
                H[a, b] = H[b, a] = rich(second)
        return g, H

    for _ in range(3):
        g, H = derivatives(t)
        t = t - np.linalg.solve(H, g)
    return t, np.linalg.inv(-derivatives(t)[1])


def ames(name, m, p, V, mean, slope, categories=("",)):
    """mean(p, X) and slope(p, X, j) return one column per outcome category."""
    def effects(p):
        values = []
        for v, own in m.blocks.items():
            for j in own:
                if v in m.refs:
                    off = m.X.copy()
                    off[:, own] = 0
                    on = off.copy()
                    on[:, j] = 1
                    values.append(np.mean(mean(p, on) - mean(p, off), axis=0))
                else:
                    values.append(np.mean(slope(p, m.X, j), axis=0))
        return np.concatenate(values)

    keys = [f"{c}:{label}" if c else label for label in m.labels[1:] for c in categories]
    for key, value, se in zip(keys, effects(p), delta(effects, p, V)):
        out(f"{name}.ame[{key}]", value)
        out(f"{name}.ame.se[{key}]", se)


def extra(name, kind, log_value, se):
    out(f"{name}.extra[{kind}]", np.exp(log_value))
    out(f"{name}.extra.se[{kind}]", np.exp(log_value) * se)
    out(f"{name}.extra.lower[{kind}]", np.exp(log_value - CRIT * se))
    out(f"{name}.extra.upper[{kind}]", np.exp(log_value + CRIT * se))


# Counts
segments = load("segments.xlsx")


def log_lindley(y, mu):
    """Poisson-Lindley in closed form. statsmodels does not have it."""
    theta = (1 - mu + np.sqrt((mu - 1) ** 2 + 8 * mu)) / (2 * mu)
    return 2 * np.log(theta) + np.log(y + theta + 2) - (y + 3) * np.log1p(theta)


for family in ("poisson", "nb", "lindley"):
    for exposed in (True, False):
        name = f"{family}.{'exposure' if exposed else 'plain'}"
        m = Prepared(segments, ["crashes", "length_km"], ["aadt_thousands", "curvature", "surface", "shoulder"],
                     {"surface": "Dry", "shoulder": "No"})
        y, length = m.data["crashes"], m.data["length_km"] if exposed else np.ones(m.n)

        def poisson(X):
            f = sm.Poisson(y, X, exposure=length).fit(method="newton", tol=1e-14, maxiter=200, disp=False)
            return f.params, f.cov_params(), f.llf

        def nb(X):
            model = sm.NegativeBinomial(y, X, exposure=length)
            f = model.fit(start_params=np.append(poisson(X)[0], 0.5), method="bfgs", gtol=1e-6, maxiter=500, disp=False)
            f = model.fit(start_params=f.params, method="newton", tol=1e-14, maxiter=50, disp=False)
            return f.params, f.cov_params(), f.llf

        def lindley(X):
            start, V, _ = poisson(X)
            size = np.sqrt(np.diag(V))
            loglike = lambda b: log_lindley(y, np.exp(X @ b) * length).sum()
            best = scipy.optimize.minimize(lambda u: -loglike(start + u * size), np.zeros(len(size)), method="BFGS")
            b, V = newton(loglike, start + best.x * size, size)
            return b, V, loglike(b)

        p, V, value = ml_report(name, m, {"poisson": poisson, "nb": nb, "lindley": lindley}[family])
        k = m.X.shape[1]
        if family == "nb":
            extra(name, "overdispersion", np.log(p[k]), np.sqrt(V[k, k]) / p[k])
            g = 2 * (value - poisson(m.X)[2])
            out(f"{name}.extra.stat", g)
            out(f"{name}.extra.p", st.chi2.sf(g, 1) / 2)
        elif family == "poisson":
            mu = np.exp(m.X @ p) * length
            out(f"{name}.pearson", np.sum((y - mu) ** 2 / mu) / (m.n - k))
        mu = np.exp(m.X @ p[:k]) * length
        for count in range(4):
            share = st.nbinom.pmf(count, 1 / p[k], 1 / (1 + p[k] * mu)) if family == "nb" else (
                st.poisson.pmf(count, mu) if family == "poisson" else np.exp(log_lindley(count, mu)))
            out(f"{name}.count.share[{count}]", np.mean(share))
        mean = lambda p, X: (np.exp(X @ p[:k]) * length)[:, None]
        ames(name, m, p, V, mean, lambda p, X, j: mean(p, X) * p[j])
        x = m.row({"aadt_thousands": 8, "curvature": 3, "surface": "Poor", "shoulder": "Yes"})
        e, s = x @ p[:k] + (np.log(2) if exposed else 0), np.sqrt(x @ V[:k, :k] @ x)
        out(f"{name}.predict", np.exp(e))
        out(f"{name}.predict.lower", np.exp(e - CRIT * s))
        out(f"{name}.predict.upper", np.exp(e + CRIT * s))


# Ordered and multinomial outcomes

SEVERITY = ["No injury", "Minor", "Serious", "Fatal"]
for model in ("ologit", "oprobit", "mlogit"):
    name = f"{model}.severity"
    m = Prepared(d, ["severity"], ["speed_limit", "aadt", "lighting", "helmet"], {"lighting": "Daylight", "helmet": "No"})
    y = np.array([SEVERITY.index(v) for v in m.data["severity"]])
    k = m.X.shape[1]

    if model == "mlogit":
        labels = [f"{c}:{label}" for c in SEVERITY[1:] for label in m.labels]

        # Both kinds are fitted on variables of similar size, then put back in their own units.
        def fit(X):
            s = X.std(axis=0)
            s[0] = 1
            f = sm.MNLogit(y, X / s).fit(method="newton", tol=1e-14, maxiter=200, disp=False)
            u = np.tile(1 / s, 3)
            return np.asarray(f.params).T.ravel() * u, f.cov_params() * np.outer(u, u), f.llf

        def prob(p, X):
            e = np.column_stack([np.zeros(len(X)), X @ p.reshape(3, -1).T])
            return scipy.special.softmax(e, axis=1)

        def slope(p, X, j):
            P, B = prob(p, X), np.append(0, p.reshape(3, -1)[:, j])
            return P * (B - (P @ B)[:, None])
    else:
        labels = m.labels[1:]
        dist = "logit" if model == "ologit" else "probit"
        F, f_ = (st.logistic.cdf, st.logistic.pdf) if model == "ologit" else (st.norm.cdf, st.norm.pdf)

        def fit(X):
            if X.shape[1] == 1:  # closed form
                counts = np.bincount(y)
                return None, None, np.sum(counts * np.log(counts / len(y)))
            s = X[:, 1:].std(axis=0)
            mod = OrderedModel(y, X[:, 1:] / s, distr=dist)
            f = mod.fit(method="bfgs", gtol=1e-7, maxiter=2000, disp=False)
            q = X.shape[1] - 1
            # statsmodels estimates the first cut and log differences; convert to the cuts
            # themselves and finish with Newton steps on its own log-likelihood.
            cuts = mod.transform_threshold_params(f.params)[1:-1]
            theta = np.append(f.params[:q], cuts)
            back = lambda t: np.concatenate([t[:q + 1], np.log(np.diff(t[q:]))])
            loglike = lambda t: mod.loglike(back(t))

            basis = np.sqrt(np.diag(f.cov_params()))
            spread = np.append(basis[:q], np.full(len(cuts), basis[q]))
            theta, V = newton(loglike, theta, spread)
            u = np.append(1 / s, np.ones(len(cuts)))
            return theta * u, V * np.outer(u, u), loglike(theta)

        def prob(p, X):
            e = X[:, 1:] @ p[:k - 1]
            cum = np.column_stack([np.zeros(len(X)), *[F(c - e) for c in p[k - 1:]], np.ones(len(X))])
            return np.diff(cum, axis=1)

        def slope(p, X, j):
            e = X[:, 1:] @ p[:k - 1]
            pdf = np.column_stack([np.zeros(len(X)), *[f_(c - e) for c in p[k - 1:]], np.zeros(len(X))])
            return -np.diff(pdf, axis=1) * p[j - 1]

    p, V, value = ml_report(name, m, fit, labels)
    out(f"{name}.share.correct", np.mean(prob(p, m.X).argmax(axis=1) == y))
    if model != "mlogit":
        for c in range(3):
            z, s = p[k - 1 + c], np.sqrt(V[k - 1 + c, k - 1 + c])
            for key, number in (("extra", z), ("extra.se", s), ("extra.lower", z - CRIT * s), ("extra.upper", z + CRIT * s)):
                out(f"{name}.{key}[{SEVERITY[c]}|{SEVERITY[c + 1]}]", number)
    ames(name, m, p, V, prob, slope, SEVERITY)
    x = m.row({"speed_limit": 80, "aadt": 20000, "lighting": "Dark - unlit", "helmet": "Yes"})[None, :]
    value, s = prob(p, x)[0], delta(lambda t: prob(t, x)[0], p, V)
    for c in range(4):
        out(f"{name}.predict[{SEVERITY[c]}]", value[c])
        out(f"{name}.predict.lower[{SEVERITY[c]}]", value[c] - CRIT * s[c])
        out(f"{name}.predict.upper[{SEVERITY[c]}]", value[c] + CRIT * s[c])


# Durations. statsmodels has Cox regression but no parametric duration models, so their
# likelihoods are written with SciPy's distributions and maximised here.
incidents = load("incidents.xlsx")
for model in ("exponential", "weibull", "logNormal", "logLogistic", "cox"):
    name = f"{model}.incidents"
    m = Prepared(incidents, ["duration_min", "cleared"], ["lanes_blocked", "response_min", "incident_type", "truck_involved"],
                 {"incident_type": "Breakdown", "truck_involved": "No"})
    time, event = m.data["duration_min"].astype(float), m.data["cleared"] == "Yes"
    k = m.X.shape[1]
    x = m.row({"lanes_blocked": 2, "response_min": 15, "incident_type": "Crash", "truck_involved": "Yes"})
    if model != "cox":
        shaped = model != "exponential"

        def law(p, X):
            scale, shape = np.exp(X @ p[:X.shape[-1]]), np.exp(p[X.shape[-1]]) if shaped else 1
            return {"exponential": lambda: st.expon(scale=scale), "weibull": lambda: st.weibull_min(shape, scale=scale),
                    "logNormal": lambda: st.lognorm(1 / shape, scale=scale),
                    "logLogistic": lambda: st.fisk(shape, scale=scale)}[model]()

        def fit(X):
            def loglike(p):
                d = law(p, X)
                return np.sum(np.where(event, d.logpdf(time), d.logsf(time)))

            ols = sm.OLS(np.log(time), X).fit()
            start = np.append(ols.params, [0.3] * shaped)
            best = scipy.optimize.minimize(lambda p: -loglike(p), start, method="BFGS")
            p, V = newton(loglike, best.x, np.append(ols.bse, [0.04] * shaped))
            return p, V, loglike(p)

        p, V, value = ml_report(name, m, fit)
        if model == "weibull":
            extra(name, "weibullShape", p[k], np.sqrt(V[k, k]))
        elif shaped:
            extra(name, "durationScale", -p[k], np.sqrt(V[k, k]))
        middle = lambda t: np.log(law(t, x).median())
        average = lambda t: np.mean(law(p, m.X).sf(t))
    else:
        def fit(X):
            if X.shape[1] == 1:
                mod = PHReg(time, np.zeros((m.n, 1)), status=event, ties="efron")
                return None, None, mod.loglike(np.zeros(1))
            mod = PHReg(time, X[:, 1:], status=event, ties="efron")
            b = mod.fit().params
            for _ in range(4):
                b = b - np.linalg.solve(mod.hessian(b), mod.score(b))
            return b, np.linalg.inv(-mod.hessian(b)), mod.loglike(b)

        p, V, value = ml_report(name, m, fit, m.labels[1:])
        base = np.array([np.mean(m.X[:, 1]), np.mean(m.X[:, 2]), 0, 0, 0])
        middle = lambda t: (x[1:] - base) @ t
        risk = np.exp(m.X[:, 1:] @ p)

        def average(limit):
            hazard = 0
            for t in np.unique(time[event & (time <= limit)]):
                ended = event & (time == t)
                hazard += sum(1 / (risk[time >= t].sum() - i / ended.sum() * risk[ended].sum()) for i in range(ended.sum()))
            return np.mean(np.exp(-hazard * risk))
    s = delta(lambda t: [middle(t)], p, V)[0]
    out(f"{name}.predict", np.exp(middle(p)))
    out(f"{name}.predict.lower", np.exp(middle(p) - CRIT * s))
    out(f"{name}.predict.upper", np.exp(middle(p) + CRIT * s))
    km = SurvfuncRight(time, event)
    for t in (10, 30, 60):
        out(f"{name}.km[{t}]", km.surv_prob[km.surv_times <= t][-1])
        out(f"{name}.survival[{t}]", average(time[event & (time <= t)].max()))


# Random intercepts
sites = load("sites.xlsx")
name = "mixed.sites"
m = Prepared(sites, ["speed", "site"], ["headway_s", "vehicle_type", "speed_limit", "camera"], {"vehicle_type": "Car", "camera": "No"})
y, site, k = m.data["speed"].astype(float), m.data["site"], m.X.shape[1]
members = [np.flatnonzero(site == s) for s in np.unique(site)]
by_size = {size: [i for i in members if len(i) == size] for size in {len(i) for i in members}}


def fit(X):
    q = X.shape[1]
    f = sm.MixedLM(y, X, groups=site).fit(reml=False, method=["bfgs", "cg"], gtol=1e-9)
    if q < k:
        return None, None, f.llf  # smaller models are needed only for their likelihood
    start = np.concatenate([f.fe_params, [np.log(f.cov_re[0, 0]) / 2, np.log(f.scale) / 2]])

    def covariance(p, n):
        return np.exp(2 * p[q]) + np.diag(np.full(n, np.exp(2 * p[q + 1])))

    def loglike(p):
        # Groups of equal size share a covariance matrix.
        r = y - X @ p[:q]
        return sum(np.sum(st.multivariate_normal.logpdf(np.array([r[i] for i in same]), cov=covariance(p, size)))
                   for size, same in by_size.items())

    assert abs(loglike(start) - f.llf) < 1e-6
    p, V = newton(loglike, start, np.append(np.sqrt(np.diag(f.cov_params()))[:q], [0.12, 0.03]))
    # Coefficients get the usual (X'V^-1 X)^-1.
    V[:q, :] = 0
    V[:, :q] = 0
    V[:q, :q] = np.linalg.inv(sum(X[i].T @ np.linalg.solve(covariance(p, len(i)), X[i]) for i in members))
    return p, V, loglike(p)


p, V, value = ml_report(name, m, fit, pseudo=False)
extra(name, "groupDeviation", p[k], np.sqrt(V[k, k]))
extra(name, "residualDeviation", p[k + 1], np.sqrt(V[k + 1, k + 1]))
g = 2 * (value - sm.OLS(y, m.X).fit().llf)
out(f"{name}.extra.stat", g)
out(f"{name}.extra.p", st.chi2.sf(g, 1) / 2)
between, within = np.exp(2 * p[k:])
out(f"{name}.icc", between / (between + within))
r = y - m.X @ p[:k]
for i in members[:5]:
    out(f"{name}.group[{site[i[0]]}]", between * r[i].sum() / (within + len(i) * between))
x = m.row({"headway_s": 4, "vehicle_type": "Truck", "speed_limit": 80, "camera": "Yes"})
e, s = x @ p[:k], np.sqrt(x @ V[:k, :k] @ x)
out(f"{name}.predict", e)
out(f"{name}.predict.lower", e - CRIT * s)
out(f"{name}.predict.upper", e + CRIT * s)


# Zero-inflated counts with statsmodels. It has no Conway-Maxwell-Poisson regression, so that
# likelihood is written and maximised here.
intersections = load("intersections.xlsx")
COUNTS = np.arange(251)
LOG_FACTORIALS = scipy.special.gammaln(COUNTS + 1)
last_shift = np.zeros(0)


def cmp_table(mu, nu):
    """log P(count) for every row and count, at the given means."""
    global last_shift
    # log(lambda) - nu log(mu), started from the previous call because most differ little from it.
    shift = last_shift.copy() if len(last_shift) == len(mu) else np.zeros(len(mu))
    for _ in range(100):
        w = (nu * np.log(mu) + shift)[:, None] * COUNTS - nu[:, None] * LOG_FACTORIALS
        table = scipy.special.log_softmax(w, axis=1)
        P = np.exp(table)
        mean = P @ COUNTS
        step = (mean - mu) / (P @ COUNTS**2 - mean**2)
        if np.max(np.abs(step)) < 1e-13:
            break
        shift -= np.clip(step, -0.5, 0.5)
    last_shift = shift if np.all(np.isfinite(shift)) else np.zeros(len(mu))
    return table


BOTH = ["vehicles_thousands", "signal"]
CASES = (
        ("zip.plain", "zip", True, []), ("zip.second", "zip", True, BOTH), ("zinb.plain", "zinb", True, []),
        ("zinb.second", "zinb", True, BOTH), ("cmp.plain", "cmp", False, []), ("cmp.exposure", "cmp", True, []),
        ("hcmp.second", "cmp", False, BOTH))


def check_counts(name, kind, exposed, others):
    inflated = kind != "cmp"
    outcome = "angle_crashes" if inflated else "near_misses"
    names = ["vehicles_thousands", "approach_speed", "lighting"] + ([] if inflated else ["signal"])
    refs = {"lighting": "Good", "signal": "No"}
    m = Prepared(intersections, [outcome, "years"] + others, names, {v: refs[v] for v in names if v in refs})
    m2 = Prepared(intersections, [outcome, "years"] + names, others, {v: refs[v] for v in others if v in refs})
    y, length = m.data[outcome].astype(int), m.data["years"].astype(float) if exposed else np.ones(m.n)
    X0, Z0, k, q = m.X, m2.X, m.X.shape[1], m2.X.shape[1]
    rows = np.arange(m.n)

    def fit(X, Z=Z0, kind=kind):
        a, b = X.shape[1], Z.shape[1]
        poisson = sm.Poisson(y, X, exposure=length).fit(disp=False, tol=1e-12)
        if kind == "cmp":
            def loglike(p):
                return cmp_table(np.exp(X @ p[:a]) * length, np.exp(Z @ p[a:]))[rows, y].sum()

            size = np.concatenate([poisson.bse, 0.1 / np.maximum(np.abs(Z).max(axis=0), 1)])
            start = np.append(poisson.params, np.zeros(b))
            best = scipy.optimize.minimize(lambda u: -loglike(start + u * size), np.zeros(a + b), method="BFGS",
                                           options={"gtol": 1e-3})
            p, V = newton(loglike, start + best.x * size, np.sqrt(np.diag(best.hess_inv)) * size)
            return p, V, loglike(p)
        model = (sm.ZeroInflatedPoisson if kind == "zip" else sm.ZeroInflatedNegativeBinomialP)(
            y, X, exog_infl=Z, exposure=length)
        # statsmodels puts the zero part first.
        order = np.r_[b:a + b, 0:b, a + b:a + b + (kind == "zinb")].astype(int)
        start = np.concatenate([np.zeros(b), poisson.params, [0.5] * (kind == "zinb")])
        f = model.fit(start_params=start, method="bfgs", maxiter=2000, gtol=1e-6, disp=False)
        p, V = newton(model.loglike, f.params, f.bse)
        value = model.loglike(p)
        p, V = p[order], V[np.ix_(order, order)]
        if kind == "zinb":  # from alpha to its logarithm
            u = np.append(np.ones(a + b), 1 / p[-1])
            p, V = np.append(p[:-1], np.log(p[-1])), V * np.outer(u, u)
        return p, V, value

    p, V, value = ml_report(name, m, fit, pseudo=kind == "cmp" and not others)
    se = np.sqrt(np.diag(V))
    if inflated or others:
        for j, label in enumerate(m2.labels):
            out(f"{name}.second.coef[{label}]", p[k + j])
            out(f"{name}.second.se[{label}]", se[k + j])
        for v, own in m2.blocks.items():
            g = 2 * (value - fit(X0, np.delete(Z0, own, axis=1))[2])
            out(f"{name}.second.test.stat[{v}]", g)
            out(f"{name}.second.test.p[{v}]", st.chi2.sf(g, len(own)))
    else:
        extra(name, "cmpDispersion", p[k], se[k])
    if inflated:
        out(f"{name}.extra.zeros", np.mean(scipy.special.expit(Z0 @ p[k:k + q])))
    if kind == "zinb":
        extra(name, "overdispersion", p[-1], se[-1])
    simpler = (fit(X0, kind="zip")[2] if kind == "zinb" else fit(X0, Z0[:, :1])[2] if others and not inflated
               else sm.Poisson(y, X0, exposure=length).fit(disp=False, tol=1e-12).llf if not others else None)
    if simpler is not None:
        g = 2 * (value - simpler)
        out(f"{name}.extra.stat", g)
        out(f"{name}.extra.p", st.chi2.sf(g, 1) / 2 if inflated else st.chi2.sf(g, max(1, len(others))))

    mu, second = np.exp(X0 @ p[:k]) * length, Z0 @ p[k:k + q]
    if kind == "cmp":
        shares = np.exp(cmp_table(mu, np.exp(second)))[:, :4]
    else:
        base = [st.poisson.pmf(c, mu) if kind == "zip" else st.nbinom.pmf(c, np.exp(-p[-1]), 1 / (1 + np.exp(p[-1]) * mu))
                for c in range(4)]
        shares = scipy.special.expit(-second)[:, None] * np.array(base).T
        shares[:, 0] += scipy.special.expit(second)
    for count in range(4):
        out(f"{name}.count.share[{count}]", np.mean(shares[:, count]))

    def expected(p, X, Z, length):
        return np.exp(X @ p[:k]) * length * (scipy.special.expit(-(Z @ p[k:k + q])) if inflated else 1)

    def effects(p):
        """Changes a variable in both parts. Numeric ones use the exact derivative."""
        values = []
        for v in dict.fromkeys(names + (others if inflated else [])):
            for level in range(len(m.blocks.get(v) or m2.blocks.get(v))):
                own, own2 = m.blocks.get(v, []), m2.blocks.get(v, []) if inflated else []
                if v in refs:
                    X, Z = X0.copy(), Z0.copy()
                    X[:, own] = 0
                    Z[:, own2] = 0
                    before = expected(p, X, Z, length)
                    if own:
                        X[:, own[level]] = 1
                    if own2:
                        Z[:, own2[level]] = 1
                    values.append(np.mean(expected(p, X, Z, length) - before))
                else:
                    slope = (p[own[0]] if own else 0) - (p[k + own2[0]] * scipy.special.expit(Z0 @ p[k:k + q]) if own2 else 0)
                    values.append(np.mean(expected(p, X0, Z0, length) * slope))
        return np.array(values)

    keys = m.labels[1:] + [label for label in m2.labels[1:] if inflated and label not in m.labels]
    for key, effect, s in zip(keys, effects(p), delta(effects, p, V)):
        out(f"{name}.ame[{key}]", effect)
        out(f"{name}.ame.se[{key}]", s)
    at = {"vehicles_thousands": 20, "approach_speed": 60, "lighting": "Poor", "signal": "Yes"}
    middle = lambda p: np.log(expected(p, m.row(at), m2.row(at), 2 if exposed else 1))
    s = delta(lambda p: [middle(p)], p, V)[0]
    out(f"{name}.predict", np.exp(middle(p)))
    out(f"{name}.predict.lower", np.exp(middle(p) - CRIT * s))
    out(f"{name}.predict.upper", np.exp(middle(p) + CRIT * s))


def check_lindley(name, exposed):
    """Negative binomial-Lindley with the Lindley mean at 1 (theta = sqrt 2). No package has it.
    The negative binomial is averaged over the Lindley distribution by Gauss-Legendre quadrature."""
    names = ["vehicles_thousands", "approach_speed", "lighting"]
    m = Prepared(intersections, ["angle_crashes", "years"], names, {"lighting": "Good"})
    y, length = m.data["angle_crashes"].astype(float), m.data["years"].astype(float) if exposed else np.ones(m.n)
    k, theta = m.X.shape[1], np.sqrt(2)
    # In v = sqrt(epsilon) the integrand is smooth from 0 on, and nothing is left beyond 6.
    nodes, weights = np.polynomial.legendre.leggauss(160)
    v = 3 * (nodes + 1)
    epsilon = v**2
    weights = 3 * weights * 2 * v * theta**2 / (1 + theta) * (1 + epsilon) * np.exp(-theta * epsilon)

    def mass(y, mu, log_alpha):
        size, mean = np.exp(-log_alpha), mu[:, None] * epsilon
        y = np.broadcast_to(y, mu.shape)
        front = scipy.special.gammaln(y + size) - scipy.special.gammaln(size) - scipy.special.gammaln(y + 1)
        inside = np.exp(front[:, None] - size * np.log1p(mean / size) + y[:, None] * np.log(mean / (size + mean)))
        return inside @ weights

    def fit(X):
        poisson = sm.Poisson(y, X, exposure=length).fit(disp=False, tol=1e-12)
        size, start = np.append(poisson.bse, 0.2), np.append(poisson.params, -0.5)
        loglike = lambda p: np.log(mass(y, np.exp(X @ p[:-1]) * length, p[-1])).sum()
        best = scipy.optimize.minimize(lambda u: -loglike(start + u * size), np.zeros(len(size)), method="BFGS",
                                       options={"gtol": 1e-4})
        p, V = newton(loglike, start + best.x * size, np.sqrt(np.diag(best.hess_inv)) * size)
        return p, V, loglike(p)

    p, V, _ = ml_report(name, m, fit)
    extra(name, "overdispersion", p[k], np.sqrt(V[k, k]))
    mu = np.exp(m.X @ p[:k]) * length
    for count in range(4):
        out(f"{name}.count.share[{count}]", np.mean(mass(float(count), mu, p[k])))
    mean = lambda p, X: (np.exp(X @ p[:k]) * length)[:, None]
    ames(name, m, p, V, mean, lambda p, X, j: mean(p, X) * p[j])
    x = m.row({"vehicles_thousands": 20, "approach_speed": 60, "lighting": "Poor"})
    e, s = x @ p[:k] + (np.log(2) if exposed else 0), np.sqrt(x @ V[:k, :k] @ x)
    out(f"{name}.predict", np.exp(e))
    out(f"{name}.predict.lower", np.exp(e - CRIT * s))
    out(f"{name}.predict.upper", np.exp(e + CRIT * s))


# Each model runs in its own process, and the results are printed in the usual order.
sys.stdout.flush()
jobs = []
for check, case in [(check_counts, c) for c in CASES] + [
        (check_lindley, ("nblindley.exposure", True)), (check_lindley, ("nblindley.plain", False))]:
    file = tempfile.TemporaryFile("w+")
    job = os.fork()
    if job == 0:
        status = 1
        try:
            with contextlib.redirect_stdout(file):
                check(*case)
            file.flush()
            status = 0
        except Exception:
            traceback.print_exc()
        os._exit(status)
    jobs.append((job, file))
failed = [os.waitpid(job, 0)[1] for job, _ in jobs]
if any(failed):
    sys.exit("A count model check failed.")
for _, file in jobs:
    file.seek(0)
    print(file.read(), end="")
