"""Makes data/clinic_visits.csv, synthetic data for the zero-inflated models with random slopes. Running it again gives the same file.

Visits of patients to 80 clinics. Some patients never come, more often those who live far away. Clinics differ in how often patients
come, in what age does to it, in how many never come and in what distance does to that.
"""
import csv
import os

import numpy as np

rng = np.random.default_rng(20261231)
rows = []
for clinic in range(80):
    a, b, c, d = rng.normal(size=4)
    count, slope = 0.5 * a, 0.3 * (0.4 * a + np.sqrt(1 - 0.4**2) * b)
    never, far = 1.0 * c, 0.8 * (0.3 * c + np.sqrt(1 - 0.3**2) * d)
    for _ in range(rng.integers(12, 21)):
        months, age, distance = int(rng.integers(3, 13)), round(rng.normal(), 2), round(rng.normal(), 2)
        plan = ("Basic", "Plus")[int(rng.random() < 0.4)]
        mean = months * np.exp(-0.9 + count + (0.25 + slope) * age + 0.3 * (plan == "Plus"))
        extra = rng.random() < 1 / (1 + np.exp(-(-0.8 + never + (0.5 + far) * distance)))
        visits = 0 if extra else rng.poisson(mean * rng.gamma(1 / 0.25, 0.25))
        rows.append([f"C{clinic + 1:02d}", visits, months, f"{age:.2f}", f"{distance:.2f}", plan])
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "clinic_visits.csv"), "w", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["clinic", "visits", "months", "age_score", "distance_score", "plan"])
    writer.writerows(rows)
