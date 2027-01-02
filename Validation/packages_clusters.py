"""Compares the app's standard errors for related rows with statsmodels, on data that come with R. Run it from this folder:
    python3 packages_clusters.py <path to oas-study>
statsmodels multiplies by (n - 1)/(n - parameters) in every model, which the app does in linear regression only."""
import csv, io, subprocess, sys, tempfile
import numpy as np, pandas as pd, statsmodels.api as sm

data = pd.read_csv(io.StringIO(subprocess.run(["Rscript", "--vanilla", "-e", "write.csv(MASS::epil, row.names = FALSE)"], capture_output=True, text=True, check=True).stdout))
data["any"], data["logy"] = np.where(data.y > 4, "Yes", "No"), np.log1p(data.y)
file = tempfile.mktemp(suffix=".csv")
data[["y", "trt", "base", "age", "subject", "any", "logy"]].to_csv(file, index=False)
# Columns of a similar size keep the optimizers exact.
size = np.array([1, 1, 10, 10])
X, n, failures = np.column_stack([np.ones(len(data)), data.trt == "progabide", data.base, data.age]) / size, len(data), 0
for model, outcome, build in [("linear", "logy", sm.OLS), ("logit", "any", sm.Logit), ("probit", "any", sm.Probit), ("poisson", "y", sm.Poisson), ("negativeBinomial", "y", sm.NegativeBinomial)]:
    options = ["--event", "Yes"] if outcome == "any" else []
    out = subprocess.run([sys.argv[1], "fit", file, model, outcome, "-", "--cluster", "subject", *options, "trt=placebo", "base", "age"], capture_output=True, text=True, check=True).stdout
    app = np.array([[float(v) for v in row[1:3]] for row in list(csv.reader(io.StringIO(out)))[:4]])
    y = (data[outcome] == "Yes" if outcome == "any" else data[outcome]).to_numpy(float)
    how = {} if model == "linear" else dict(method="newton", maxiter=100, disp=0, tol=1e-12)
    if model == "negativeBinomial":
        start = np.append(sm.Poisson(y, X).fit(disp=0).params, 0.5)
        how = dict(start_params=build(y, X).fit(start_params=start, method="bfgs", maxiter=2000, gtol=1e-9, disp=0).params, **how)
    fit = build(y, X).fit(cov_type="cluster", cov_kwds={"groups": data.subject.to_numpy()}, **how)
    se = fit.bse[:4] * (1 if model == "linear" else np.sqrt((n - len(fit.params)) / (n - 1)))
    for name, a, b in [("coefficients", app[:, 0], fit.params[:4] / size), ("standard errors", app[:, 1], se / size)]:
        worst = np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-3))
        failures += worst > 2e-5
        print(f"  {'ok  ' if worst <= 2e-5 else 'FAIL'} {model}: {name:20} {worst:.1e}")
print(failures, "failed")
sys.exit(failures > 0)
