"""Makes data/workshops.csv: boxes packed and faults found per shift in 30 workshops. The data are made up.

Boxes vary less than Poisson within a workshop, and less still for trained workers; faults vary more. Both are Conway-Maxwell-Poisson counts
with a random intercept for each workshop, so that the models of section 14 of Docs/Maths.md have something to find.
"""
import csv
import os

import numpy as np
from scipy.special import gammaln

rng = np.random.default_rng(20270101)
K = np.arange(400)


def draw(mean, nu):
    low, high = -60.0, 60.0
    for _ in range(100):
        t = (low + high) / 2
        a = K * t - nu * gammaln(K + 1)
        p = np.exp(a - a.max())
        p /= p.sum()
        low, high = (low, t) if p @ K > mean else (t, high)
    return int(rng.choice(K, p=p))


rows = []
for j in range(30):
    packing, finding = 0.35 * rng.normal(), 0.6 * rng.normal()
    for _ in range(rng.integers(6, 15)):
        hours, experience = round(float(rng.uniform(1, 3)), 1), round(float(rng.gamma(3, 2)), 1)
        shift, trained = str(rng.choice(["Day", "Evening", "Night"], p=[0.5, 0.3, 0.2])), rng.random() < 0.5
        boxes = draw(hours * np.exp(0.9 + 0.04 * experience - 0.25 * (shift == "Night") + packing), np.exp(0.5 + 0.7 * trained - 0.03 * experience))
        faults = draw(hours * np.exp(0.6 - 0.05 * experience + 0.4 * (shift == "Night") + 0.15 * (shift == "Evening") + finding), 0.5)
        rows.append([f"W{j + 1:02d}", boxes, faults, hours, experience, shift, "Yes" if trained else "No"])
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "workshops.csv"), "w", newline="") as f:
    out = csv.writer(f, lineterminator="\n")
    out.writerow(["workshop", "boxes", "faults", "hours", "experience", "shift", "trained"])
    out.writerows(rows)
