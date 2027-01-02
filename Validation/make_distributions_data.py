"""Makes data/distributions.csv: one column per distribution, drawn from it. Running it again gives the same file."""
import csv
from pathlib import Path

import numpy as np

from distributions import TRUTH, frozen

ROWS = 300
columns = {}
for i, (kind, p) in enumerate(TRUTH.items()):
    rng = np.random.default_rng([31, i])
    if kind == "kumaraswamy": x = (1 - (1 - rng.random(ROWS)) ** (1 / p[1])) ** (1 / p[0])
    elif kind == "logitNormal": x = 1 / (1 + np.exp(-rng.normal(*p, ROWS)))
    elif kind == "zeroInflatedPoisson": x = np.where(rng.random(ROWS) < p[1], 0, rng.poisson(p[0], ROWS))
    elif kind == "zeroInflatedNegativeBinomial":
        x = np.where(rng.random(ROWS) < p[2], 0, rng.negative_binomial(p[0], p[0] / (p[0] + p[1]), ROWS))
    elif kind == "zeroTruncatedPoisson":
        x = rng.poisson(p[0], 20 * ROWS)
        x = x[x > 0][:ROWS]
    else: x = frozen(kind, p).rvs(ROWS, random_state=rng)
    columns[kind] = [f"{v:.0f}" if np.issubdtype(np.asarray(x).dtype, np.integer) else f"{v:.6g}" for v in x]
with open(Path(__file__).parent / "data" / "distributions.csv", "w", newline="") as f:
    out = csv.writer(f, lineterminator="\n")
    out.writerow(columns)
    out.writerows(zip(*columns.values()))
