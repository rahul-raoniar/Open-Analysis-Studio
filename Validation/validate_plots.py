"""Reference numbers from Python for the plots of the data. Prints key,value pairs.

Usage: validate_plots.py <data folder>
"""
import sys

import numpy as np
import pandas as pd
import scipy.stats as st
import statsmodels.api as sm
from matplotlib.cbook import boxplot_stats

data = pd.read_csv(sys.argv[1] + "/trips.csv", keep_default_na=False, na_values=["", "NA"])


def out(key, value):
    print(f"{key},{float(value)!r}")


for name in ("hours", "minutes", "curvature", "warnings"):
    x, key = data[name].dropna().to_numpy(float), f"plots.{name}."
    out(key + "bins", len(np.histogram_bin_edges(x, "fd")) - 1)
    edges = x.min() + np.arange(13) * (np.ptp(x) / 12)
    edges[-1] = x.max()
    for k, count in enumerate(np.histogram(x, edges)[0]):
        out(f"{key}histogram[{k}]", count)
    h = 0.9 * min(x.std(ddof=1), st.iqr(x) / 1.34) * len(x) ** -0.2
    out(key + "bandwidth", h)
    kernel = st.gaussian_kde(x, h / x.std(ddof=1))
    for k, d in enumerate(kernel(x.min() + np.ptp(x) * np.arange(7) / 6)):
        out(f"{key}density[{k}]", d)
    box = boxplot_stats(x)[0]
    limits = st.t.interval(0.95, len(x) - 1, x.mean(), st.sem(x))
    for part, value in (("q1", box["q1"]), ("median", box["med"]), ("q3", box["q3"]), ("low", box["whislo"]), ("high", box["whishi"]),
                        ("outliers", len(box["fliers"])), ("outlier.sum", box["fliers"].sum()),
                        ("mean", x.mean()), ("mean.lower", limits[0]), ("mean.upper", limits[1])):
        out(key + part, value)
    slope = st.iqr(x) / (2 * st.norm.ppf(0.75))
    out(key + "qq.intercept", (box["q1"] + box["q3"]) / 2)
    out(key + "qq.slope", slope)
    for k in (0, 99, 1000):
        out(f"{key}qq.x[{k}]", st.norm.ppf((k + 0.5) / len(x)))
        out(f"{key}qq.y[{k}]", np.sort(x)[k])

for a, b in (("curvature", "minutes"), ("hours", "warnings"), ("visibility", "curvature")):
    d, key = data[[a, b]].dropna(), f"plots.{a}.{b}."
    x, y = d[a].to_numpy(float), d[b].to_numpy(float)
    fit = sm.OLS(y, sm.add_constant(x)).fit()
    for part, value in (("intercept", fit.params[0]), ("slope", fit.params[1]), ("r2", fit.rsquared), ("p", fit.pvalues[1]),
                        ("pearson", st.pearsonr(x, y)[0]), ("spearman", st.spearmanr(x, y)[0])):
        out(key + part, value)
    for at in (0.5, 2.0):
        line = fit.get_prediction([[1, at]])
        for part, value in (("line", line.predicted_mean[0]), ("line.lower", line.conf_int()[0, 0]), ("line.upper", line.conf_int()[0, 1])):
            out(f"{key}{part}[{at}]", value)
    smooth = sm.nonparametric.lowess(y, x, 2 / 3, 3, 0.0)
    values = smooth[np.unique(smooth[:, 0], return_index=True)[1], 1]
    out(key + "smooth.points", len(values))
    for k in range(0, len(values), 20):
        out(f"{key}smooth[{k}]", values[k])
