"""Makes data/demand.csv, made-up monthly demand with a season, two predictors and six later months that only have predictors. Running it again gives the same file."""
import csv
from pathlib import Path

import numpy as np

rng = np.random.default_rng(31)
n, later = 120, 6
season = np.array([0.82, 0.80, 0.93, 1.00, 1.08, 1.17, 1.25, 1.22, 1.06, 0.97, 0.86, 0.84])
level, error, price, rows = 200.0, 0.0, 30.0, []
for t in range(n + later):
    level *= 1 + 0.004 + rng.normal(0, 0.012)
    error = 0.55 * error + rng.normal(0, 4)
    price = 30 + 0.8 * (price - 30) + rng.normal(0, 1.5)
    warm = 15 + 9 * np.sin(2 * np.pi * (t - 3) / 12) + rng.normal(0, 2)
    sales = level * season[t % 12] * (1 + rng.normal(0, 0.03))
    trips = 120 - 1.6 * price + 0.9 * warm + error
    rows.append([f"{2015 + t // 12}-{t % 12 + 1:02d}-01", *((f"{sales:.2f}", f"{trips:.3f}") if t < n else ("", "")), f"{price:.3f}", f"{warm:.2f}"])
with open(Path(__file__).parent / "data" / "demand.csv", "w", newline="") as f:
    out = csv.writer(f, lineterminator="\n")
    out.writerow("month sales trips price warmth".split())
    # Not in the order of time, so that the programs have to sort the rows.
    for i in rng.permutation(len(rows)):
        out.writerow(rows[i])
