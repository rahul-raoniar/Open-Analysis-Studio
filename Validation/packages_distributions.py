"""Distributions against SciPy's own fitter and bootstrap test, on data/distributions.csv. The app's numbers come from the engine:

    oas-validate data newton accelerate distributions > app.csv
    oas-study distributions data/distributions.csv pvalues > pvalues.csv
    python3 packages_distributions.py data app.csv pvalues.csv

The log-likelihood of scipy.stats.<distribution>.fit may not be above the app's. The p-values of scipy.stats.goodness_of_fit are from
other random samples, so they may differ by the error of two simulations.
"""
import csv
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
import scipy.stats as st

from distributions import TRUTH, frozen

warnings.filterwarnings("ignore")
data = pd.read_csv(sys.argv[1] + "/distributions.csv")
app = {k: float(v) for k, v in csv.reader(open(sys.argv[2]))}
pvalues = {r[0]: [float(v) for v in r[1:4]] for r in csv.reader(open(sys.argv[3]))}
# Distributions whose fitter in SciPy is fast enough to run a thousand times.
TESTED = ["normal", "logistic", "laplace", "gumbelMaximum", "gumbelMinimum", "exponential", "rayleigh", "gamma", "weibull", "lognormal", "inverseGaussian", "halfNormal"]


def fixed(kind):
    d = frozen(kind, TRUTH[kind])
    return {} if kind in list(TRUTH)[:15] else {"floc": 0, **({"fscale": 1} if kind in ("beta", "chiSquared") else {})}, d.dist


def fit(kind):
    extra, d = fixed(kind)
    x = data[kind].to_numpy(float)
    return kind, d.logpdf(x, *d.fit(x, **extra)).sum()


def test(kind):
    x, (extra, d) = data[kind].to_numpy(float), fixed(kind)
    known = {"loc": 0} if extra else {}
    return kind, [st.goodness_of_fit(d, x, known_params=known, statistic=s, n_mc_samples=499, rng=np.random.default_rng(3)).pvalue for s in ("ad", "cvm", "ks")]


if __name__ == "__main__":
    kinds = [k for k in list(TRUTH)[:list(TRUTH).index("poisson")] if frozen(k, TRUTH[k]) is not None]
    worst = 0
    with Pool(4) as pool:
        for kind, l in pool.imap(fit, kinds):
            ours = app[f"distributions.{kind}.logLik"]
            worst = max(worst, l - ours)
            print(f"{kind:<30} log-likelihood: app {ours:.6f}, scipy {l:.6f}{'  SCIPY HIGHER' if l > ours + 1e-6 else ''}")
        print(f"\nscipy is above the app by at most {max(worst, 0):.1e}\n")
        for kind, p in pool.imap(test, TESTED):
            limit = [4 * (max(q * (1 - q), 0.002) * (1 / 499 + 1 / 999)) ** 0.5 for q in pvalues[kind]]
            ok = all(abs(a - b) < l for a, b, l in zip(p, pvalues[kind], limit))
            print(f"{kind:<16} p-values (AD, CvM, KS): app {pvalues[kind]}, scipy {[round(float(v), 3) for v in p]}{'' if ok else '  DIFFERENT'}")
