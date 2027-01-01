"""The volatility models from the package arch, to set beside the results of the app. Usage: packages_volatility.py <data folder>

Its first variances are set to the mean squared error at the solution, as in the app.
"""
import csv
import sys
from pathlib import Path

import numpy as np
from arch import arch_model

with open(Path(sys.argv[1]) / "markets.csv") as f:
    table = sorted(csv.DictReader(f), key=lambda r: int(r["day"]))
for name, value, kind, p, o, q, dist in [("arch", "calm", "ARCH", 2, 0, 0, "normal"), ("garch", "calm", "GARCH", 1, 0, 1, "normal"), ("garch.t", "returns", "GARCH", 1, 0, 1, "t"),
                                         ("gjr", "returns", "GARCH", 1, 1, 1, "normal"), ("egarch", "returns", "EGARCH", 1, 1, 1, "normal"), ("egarch.t", "returns", "EGARCH", 1, 1, 1, "t")]:
    y = np.array([float(r[value]) for r in table])
    start = np.var(y)
    for _ in range(8):
        fit = arch_model(y, mean="Constant", vol=kind, p=p, o=o, q=q, dist=dist, rescale=False).fit(disp="off", backcast=np.log(start) if kind == "EGARCH" else start, tol=1e-12, options={"maxiter": 2000})
        start = np.mean(fit.resid ** 2)
    print(name, *(f"{k}={v:.5f}" for k, v in fit.params.items()), f"loglik={fit.loglikelihood:.5f}")
