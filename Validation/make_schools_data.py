"""Makes data/schools.csv, synthetic data for the zero-inflated models with random intercepts. Running it again gives the same file.

Days that pupils of 45 schools were absent. Some pupils are never absent, more often members of a club. Schools differ both in how
often pupils are absent and in how many never are.
"""
import csv
import os

import numpy as np

rng = np.random.default_rng(20261230)
rows = []
for school in range(45):
    count, never = 0.6 * rng.normal(), 1.4 * rng.normal()
    for _ in range(rng.integers(8, 19)):
        months, distance, age = int(rng.integers(3, 11)), round(rng.gamma(2, 1.5), 1), int(rng.integers(6, 17))
        travel, club = ("Walk", "Bus", "Car")[rng.choice(3, p=[0.5, 0.3, 0.2])], rng.random() < 0.45
        mean = months * np.exp(-1.1 + count + 0.12 * distance + 0.03 * (age - 11) + {"Walk": 0, "Bus": 0.35, "Car": -0.2}[travel])
        extra = rng.random() < 1 / (1 + np.exp(-(-1.1 + never + 1.0 * club - 0.1 * distance)))
        days = 0 if extra else rng.poisson(mean * rng.gamma(1 / 0.3, 0.3))
        rows.append([f"S{school + 1:02d}", days, months, distance, age, travel, "Yes" if club else "No"])
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "schools.csv"), "w", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["school", "days_absent", "months", "distance_km", "age", "travel", "club"])
    writer.writerows(rows)
