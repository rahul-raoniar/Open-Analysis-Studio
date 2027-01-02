"""Makes data/programme.csv: eight years of monthly admissions in a region where a programme starts in July 2020, and in one without it. Made up."""
import csv
import sys
import numpy as np

random, n, start = np.random.default_rng(3320), 96, 54
t = np.arange(1, n + 1)
after = (t > start).astype(float)
season = 9 * np.cos(2 * np.pi * (t - 1) / 12) + 3 * np.sin(4 * np.pi * (t - 1) / 12)
shared, own, other = (np.zeros(n) for _ in range(3))
for e, rho, size in [(shared, 0.6, 4), (own, 0.3, 4), (other, 0.3, 4)]:
    for i in range(n):
        e[i] = (rho * e[i - 1] if i else 0) + size * random.normal()
cold = np.round(8 - 9 * np.cos(2 * np.pi * (t - 2) / 12) + 2 * random.normal(size=n), 1)
region = 150 + 0.35 * t - 14 * after - 0.5 * (t - start - 1) * after + season - 0.6 * cold + shared + own
elsewhere = 120 + 0.3 * t + season - 0.5 * cold + shared + other
with open(sys.argv[1], "w", newline="") as f:
    out = csv.writer(f, lineterminator="\n")
    out.writerow(["month", "admissions", "elsewhere", "temperature"])
    for i in range(n):
        out.writerow([f"{2016 + i // 12}-{i % 12 + 1:02d}-01", round(region[i]), round(elsewhere[i]), cold[i]])
