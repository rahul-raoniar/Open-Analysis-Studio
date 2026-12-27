"""Makes data/series.csv, synthetic monthly series for the time series tests. Running it again gives the same file."""
import csv
from pathlib import Path

import numpy as np

rng = np.random.default_rng(12)
n = 150
walk, stable, bursts, effect, spread = [100.0], [0.0], [], [0.0], 1.0
for t in range(1, n):
    walk.append(walk[-1] + 0.1 + rng.normal())
    stable.append(0.6 * stable[-1] + rng.normal())
    effect.append(0.3 * effect[-1] + 0.5 * stable[-2 if t > 1 else -1] + rng.normal())
for t in range(n):
    bursts.append(rng.normal() * spread ** 0.5)
    spread = 0.4 + 0.6 * bursts[-1] ** 2
rows = [(t + 1, walk[t], 10 + stable[t], 20 + 0.03 * t + rng.normal(), 5 + bursts[t], 3 + 0.8 * walk[t] + rng.normal(0, 1.5), 8 + effect[t], rng.poisson(3 if t < 90 else 5)) for t in range(n)]
with open(Path(__file__).parent / "data" / "series.csv", "w", newline="") as f:
    out = csv.writer(f, lineterminator="\n")
    out.writerow("month walk stable rising bursts follower effect count".split())
    # Not in the order of time, so that the programs have to sort the rows.
    for i in rng.permutation(n):
        out.writerow([rows[i][0], *(f"{v:.4f}" for v in rows[i][1:7]), rows[i][7]])
