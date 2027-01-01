"""Makes data/kitchens.csv: made-up counts of kitchens whose guests and staff matter more in some kitchens than in others.

Used for the Conway-Maxwell-Poisson models with random slopes. `meals` varies less than Poisson within a kitchen, `spills` more.
"""
import csv
import os

import numpy as np
from scipy.special import gammaln

rng = np.random.default_rng(2027)
K = np.arange(600)


def draw(mean, nu):
    """A Conway-Maxwell-Poisson count with this mean."""
    low, high = -40.0, 40.0
    for _ in range(80):
        t = (low + high) / 2
        a = t * K - nu * gammaln(K + 1.0)
        p = np.exp(a - a.max())
        p /= p.sum()
        low, high = (low, t) if p @ K > mean else (t, high)
    return int(np.searchsorted(np.cumsum(p), rng.random()))


rows = []
for kitchen in range(45):
    v = rng.normal(size=3)
    first, slope, other = 0.35 * v[0], 0.25 * (0.4 * v[0] + np.sqrt(1 - 0.16) * v[1]), 0.4 * v[2]
    for _ in range(int(rng.integers(6, 13))):
        demand, helper = round(float(rng.normal()), 1), bool(rng.random() < 0.5)
        days = int(rng.integers(1, 4))
        meals = np.exp(1.0 + first + (0.3 + slope) * demand + 0.2 * helper) * days
        spills = np.exp(0.2 + 1.3 * first - (0.2 - 1.4 * slope) * demand + (0.3 + other) * helper) * days
        rows.append([f"K{kitchen + 1:02d}", draw(meals, np.exp(0.6 + 0.3 * helper)), draw(spills, 0.6), days, demand, "Yes" if helper else "No"])

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "kitchens.csv"), "w", newline="") as f:
    out = csv.writer(f, lineterminator="\n")
    out.writerow(["kitchen", "meals", "spills", "days", "demand_score", "helper"])
    out.writerows(rows)
