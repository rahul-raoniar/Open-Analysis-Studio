"""Reference results from Python for counts before and after, with a comparison group and by Empirical Bayes. Prints key,value pairs.

Written from Docs/Maths.md, sections 35 and 36, with whole matrices. statsmodels fits the reference model, and the derivatives are those of (291).
"""
import sys

import numpy as np
import pandas as pd
import scipy.stats as st
import statsmodels.api as sm
from statsmodels.discrete.discrete_model import NegativeBinomial

everything = pd.read_csv(f"{sys.argv[1]}/programme_sites.csv").dropna(subset=["crashes"])


def report(name, method, exposure=True, units=True, manual=False, normal=False, confidence=0.95, more=(), years=False, error=True, given=None, length=False, early=False):
    def put(key, value):
        print(f"{name}.{key},{float(value):.17g}")

    d = everything.copy()
    d["w"] = d["months"].astype(float) if exposure else 1.0
    d["T"], d["A"] = d["programme"] == "yes", d["period"] == "after"
    if units:
        share = d.groupby("site")["A"].transform("mean")
        both = (share > 0) & (share < 1)
        d = d[both | ~d["T"] & ((not early) | (share < 1))] if method == "bayes" else d[both]
    t, o = d[d["T"]], d[~d["T"]]
    y, w, after = t["crashes"].to_numpy(float), t["w"].to_numpy(), t["A"].to_numpy()
    observed, count, z = y[after].sum(), y[~after].sum(), st.norm.ppf((1 + confidence) / 2)
    names, place = np.unique(t["site"] if units else np.zeros(len(t)), return_inverse=True)
    member = np.eye(len(names))[place]
    k = member[~after].T @ y[~after]

    def rate(values, year):
        own = (t["year"] == year).to_numpy()
        return values[own].sum() / w[own].sum()

    if method == "bayes":
        extra = 0.0
        if given is None:
            def matrix(x):
                columns = [np.ones(len(x))]
                for v in more:
                    columns += [(x[v] == c).to_numpy(float) for c in ("hilly", "steep")] if v == "terrain" else [x[v].to_numpy(float)]
                return np.column_stack(columns + ([] if early else [(x["year"] == c).to_numpy(float) for c in range(2019, 2025)] if years else [x["A"].to_numpy(float)]))

            base = d[~d["A"]] if early else o
            x, outcome, offset = matrix(base), base["crashes"].to_numpy(float), np.log(base["w"].to_numpy())
            size = np.abs(x).max(axis=0)
            first = sm.Poisson(outcome, x / size, offset=offset).fit(disp=0)
            model = NegativeBinomial(outcome, x / size, offset=offset)
            m = model.fit(start_params=[*first.params, 0.4], method="bfgs", gtol=1e-5, maxiter=5000, disp=0)
            m = model.fit(start_params=m.params, method="newton", maxiter=50, tol=1e-13, disp=0)
            groups = np.unique(base["site"], return_inverse=True)[1]
            sums = np.eye(groups.max() + 1)[groups].T @ model.score_obs(m.params)
            h = np.linalg.inv(model.hessian(m.params))
            v = len(sums) / (len(sums) - 1) * h @ sums.T @ sums @ h / np.outer([*size, 1], [*size, 1])
            b, a = m.params[:-1] / size, np.full(len(names), m.params[-1])
            r = matrix(t)
            mu = w * np.exp(r @ b)
            put("constant", b[0])
            put("constant.se", np.sqrt(v[0, 0]))
        else:
            mu = t["expected"].to_numpy(float)
            a = given / (member.T @ t["length"].to_numpy() / member.sum(axis=0) if length else np.ones(len(names)))
        p, ahead = member[~after].T @ mu[~after], member[after].T @ mu[after]
        weight = 1 / (1 + a * p)
        estimate = weight * p + (1 - weight) * k
        expected = estimate * ahead / p
        variance = variance_of_sites = np.sum((ahead / p) ** 2 * (1 - weight) * estimate)
        if given is None and error:
            by_unit = member[after].T @ (mu[:, None] * r)[after] / ahead[:, None] - (1 - weight)[:, None] * (member[~after].T @ (mu[:, None] * r)[~after]) / p[:, None]
            g = np.append(expected @ by_unit, np.sum(ahead * (k - p) * weight**2))
            extra = g @ v @ g
        trend = 1.0
        if early:
            # (292) to (294), over the other sites
            late = o["A"].to_numpy()
            z2 = (o["site"].to_numpy()[:, None] == np.unique(o["site"])).astype(float)
            r2 = matrix(o)
            mu2, k2 = o["w"].to_numpy() * np.exp(r2 @ b), z2[~late].T @ o["crashes"].to_numpy(float)[~late]
            p2, ahead2, alpha = z2[~late].T @ mu2[~late], z2[late].T @ mu2[late], a[0]
            weight2 = 1 / (1 + alpha * p2)
            estimate2 = weight2 * p2 + (1 - weight2) * k2
            usual, events = np.sum(estimate2 * ahead2 / p2), o["crashes"].to_numpy(float)[late].sum()
            trend = events / usual
            # d log S / d b and d log S / d log(alpha) of both groups
            level2 = (estimate2 / p2)[:, None]
            slope2 = (level2 * (z2[late].T @ (mu2[:, None] * r2)[late]) - (ahead2 / p2)[:, None] * level2 * (1 - weight2)[:, None] * (z2[~late].T @ (mu2[:, None] * r2)[~late])).sum(axis=0)
            g2 = np.append(slope2, alpha * np.sum(ahead2 * (k2 - p2) * weight2**2)) / usual
            level = (estimate / p)[:, None]
            slope = (level * (member[after].T @ (mu[:, None] * r)[after]) - (ahead / p)[:, None] * level * (1 - weight)[:, None] * (member[~after].T @ (mu[:, None] * r)[~after])).sum(axis=0)
            g1 = np.append(slope, a[0] * np.sum(ahead * (k - p) * weight**2)) / expected.sum()
            # statsmodels gives the covariance for alpha, so both slopes move from log(alpha) to alpha
            h = (g1 - g2) / np.append(np.ones(len(b)), alpha)
            total = trend * expected.sum()
            extra = total**2 * (h @ v @ h) if error else 0.0
            variance = total**2 * (variance_of_sites / expected.sum() ** 2 + 1 / events + np.sum((ahead2 / p2) ** 2 * (1 - weight2) * estimate2) / usual**2)
            expected = expected * trend
            put("trend", trend)
            put("usual", usual)
        variance += extra
        i = list(names).index("S13") if "S13" in names else 1
        put("site.before", p[i])
        put("site.ahead", ahead[i])
        put("site.weight", weight[i])
        put("site.estimate", estimate[i])
        put("site.expected", expected[i])
        put("extra", extra)
        put("alpha", a[0] if given is None else given)
        for year in (2018, 2023):
            put(f"expected[{year}]", rate(mu * (estimate / p)[place] * np.where(after, trend, 1.0), year))
        pi = expected.sum()
        relative = variance / pi**2
    else:
        ratio = (member[after].T @ w[after]) / (member[~after].T @ w[~after])
        pi, relative = ratio @ k, (ratio**2 @ k) / (ratio @ k) ** 2
        if method == "comparison":
            c, s, late = o["crashes"].to_numpy(float), o["w"].to_numpy(), o["A"].to_numpy()
            change = (c[late].sum() / s[late].sum()) / ((c[~late].sum() + 1) / s[~late].sum())
            table = np.array([[x.loc[x["year"] == year, ["crashes", "w"]].sum().to_numpy(float) for year in range(2018, 2022)] for x in (t, o)])
            rates = table[:, :, 0] / table[:, :, 1]
            steps = (rates[0, :-1] / rates[0, 1:]) * (rates[1, 1:] / rates[1, :-1]) / (1 + 1 / table[1, :-1, 0] + 1 / table[0, 1:, 0])
            drift = max(0.0, steps.var(ddof=1) - ((1 / table[:, :-1, 0]).sum() + (1 / table[:, 1:, 0]).sum()) / 3)
            put("change", change)
            put("odds", steps.mean())
            put("odds.lower", steps.mean() - z * steps.std(ddof=1) / np.sqrt(3))
            put("drift", drift)
            pi, relative = pi * change, relative + 1 / c[~late].sum() + 1 / c[late].sum() + drift
    theta = observed / pi / (1 + relative)
    spread = np.sqrt(1 / observed + relative)
    se = observed / pi * spread / (np.sqrt(1 + relative) if manual else 1 + relative)
    put("observed", observed)
    put("count", count)
    put("total", pi)
    put("variance", relative * pi**2)
    put("ratio", theta)
    put("ratio.se", se)
    put("lower", theta - z * se if normal else theta * np.exp(-z * spread))
    put("upper", theta + z * se if normal else theta * np.exp(z * spread))
    put("p", 2 * st.norm.sf(abs((theta - 1) / se if normal else np.log(theta) / spread)))
    put("rate[2018]", rate(y, 2018))


report("totals", "totals")
report("totals.together", "totals", units=False, exposure=False, normal=True)
report("comparison", "comparison")
report("comparison.manual", "comparison", exposure=False, manual=True, normal=True, confidence=0.9)
report("comparison.together", "comparison", units=False)
report("bayes", "bayes", more=["log_volume", "terrain", "length"])
report("bayes.years", "bayes", more=["log_volume"], years=True, normal=True)
report("bayes.usual", "bayes", more=["log_volume"], error=False, exposure=False)
report("bayes.early", "bayes", more=["log_volume", "terrain", "length"], early=True)
report("bayes.early.usual", "bayes", more=["log_volume"], early=True, error=False, exposure=False, normal=True, manual=True)
report("bayes.given", "bayes", given=0.4)
report("bayes.length", "bayes", given=0.5, length=True, manual=True, normal=True)
