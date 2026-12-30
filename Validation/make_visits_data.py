"""Makes data/visits.csv, synthetic data for many random parameters: visits of customers to a shop. Running it again gives the same file.

The data are simulated, not real. The effects of nine variables differ between customers, and some of them go together.
"""
import csv
import os

import numpy as np

rng = np.random.default_rng(20)
customers = 320
own = np.repeat(np.arange(customers), rng.integers(6, 13, customers))
n = len(own)
NAMES = ["price_change", "distance_km", "wait_10min", "discount", "crowding", "temperature", "music", "light", "noise"]
X = rng.normal(size=(n, 9))
X[:, 1] = np.exp(0.4 * X[:, 1]) - 0.6          # distances are above zero for nearly everyone
X[:, 2] = rng.gamma(2, 0.5, n) - 0.5
X = np.round(X, 3)
weekend = rng.uniform(size=n) < 0.4
# Tastes: the constant first. The first six go together.
S = 0.35 * np.ones((6, 6)) + 0.65 * np.eye(6)
S[2, :2] = S[:2, 2] = -0.3
tastes = np.hstack([rng.normal(size=(customers, 6)) @ np.linalg.cholesky(S).T, rng.normal(size=(customers, 4))])
b = np.array([0.3, -0.6, -0.4, -0.5, 0.5, -0.3, 0.2, 0.3, 0.2, -0.3])


def index(scale, spread, distance=None):
    """`distance` makes that effect lognormal: below zero for everyone."""
    beta = scale * b + spread * tastes
    if distance:
        beta[:, 2] = -np.exp(np.log(distance) + 0.6 * tastes[:, 2])
    return beta[own, 0] + (X * beta[own, 1:]).sum(1) + 0.4 * scale * weekend


hours = np.round(rng.uniform(0.5, 2, n), 1)
logistic = rng.logistic(size=n)
bought = np.where(index(1, 0.9) + rng.logistic(size=n) > 0, "Yes", "No")
items = rng.poisson(hours * np.exp(0.6 + index(0.5, 0.32)))
messages = rng.poisson(hours * np.exp(0.9 + index(0.5, 0.4)) * rng.gamma(3, 1 / 3, n))
comfort = np.array(["Low", "Medium", "High", "Very high"])[np.searchsorted([-1.6, 0.2, 2], index(1, 0.9) + logistic)]
minutes = np.exp(3 + index(0.5, 0.4, 0.3) + 0.5 * np.log(rng.exponential(size=n)))
limit = rng.uniform(20, 120, n)
finished = np.where(minutes <= limit, "Yes", "No")
minutes = np.maximum(0.1, np.round(np.minimum(minutes, limit), 1))
# Where it was paid: three categories, with tastes of their own.
other = rng.normal(size=(customers, 6))
pay = [0 * weekend, 0.4 + other[own, 0] + (-0.5 + 0.8 * other[own, 1]) * X[:, 0] + (0.4 + 0.8 * other[own, 2]) * X[:, 3] + 0.3 * weekend,
       -0.2 + other[own, 3] + (0.5 + 0.8 * other[own, 4]) * X[:, 0] + (-0.3 + 0.8 * other[own, 5]) * X[:, 3] - 0.3 * weekend]
paid = np.array(["Till", "Phone", "Kiosk"])[np.argmax(np.stack(pay) + rng.gumbel(size=(3, n)), 0)]

folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
with open(os.path.join(folder, "visits.csv"), "w", newline="") as f:
    out = csv.writer(f, lineterminator="\n")
    out.writerow(["customer", "bought", "items", "messages", "comfort", "minutes", "finished", "paid", "hours", *NAMES, "weekend"])
    for i in range(n):
        out.writerow([f"c{own[i] + 1:03d}", bought[i], items[i], messages[i], comfort[i], minutes[i], finished[i], paid[i], hours[i], *X[i], "Yes" if weekend[i] else "No"])
