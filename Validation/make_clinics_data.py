"""Makes data/clinics.csv, synthetic data for the multinomial logit with three random effects. Running it again gives the same file.

Patients of 70 clinics get one of four treatments. Clinics differ in how often they choose each of them, and in how strongly the choice of
surgery depends on the severity.
"""
import csv
import os

import numpy as np

rng = np.random.default_rng(20261229)
TREATMENTS = ["Advice", "Exercise", "Medicine", "Surgery"]
# The standard deviations of the three intercepts and of the slope, and their correlations.
spread = np.array([1.1, 1.0, 1.0, 0.7])
correlation = np.array([[1, 0.4, 0.1, 0], [0.4, 1, 0.3, 0.1], [0.1, 0.3, 1, -0.2], [0, 0.1, -0.2, 1]])
effects = rng.multivariate_normal(np.zeros(4), correlation * np.outer(spread, spread), size=70)
rows = []
for clinic, (exercise, medicine, surgery, slope) in enumerate(effects):
    for _ in range(rng.integers(8, 13)):
        severity, age, insured = round(rng.normal(), 2), int(rng.integers(20, 80)), rng.random() < 0.6
        index = np.array([0, 0.5 + exercise - 0.02 * (age - 50) + 0.2 * severity, 0.3 + medicine + 0.6 * severity + 0.4 * insured,
                          -0.4 + surgery + (1.0 + slope) * severity + 0.02 * (age - 50) + 0.7 * insured])
        p = np.exp(index - index.max())
        treatment = TREATMENTS[np.searchsorted(np.cumsum(p / p.sum()), rng.random())]
        rows.append([f"C{clinic + 1:02d}", treatment, severity, age, "Yes" if insured else "No"])
with open(os.path.join(os.path.dirname(__file__), "data", "clinics.csv"), "w", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["clinic", "treatment", "severity", "age", "insured"])
    writer.writerows(rows)
