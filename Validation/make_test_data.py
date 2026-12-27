"""Makes data/tests.csv, synthetic data for the hypothesis tests. Running it again gives the same file."""
import csv
from pathlib import Path

import numpy as np

rng = np.random.default_rng(20)
with open(Path(__file__).parent / "data" / "tests.csv", "w", newline="") as f:
    out = csv.writer(f, lineterminator="\n")
    out.writerow("group sex site before after later other visits rater_1 rater_2 answer_1 answer_2 answer_3 months relapse".split())
    levels = ["High", "Low", "Middle"]
    for i in range(120):
        g, sex, site = i % 3, int(rng.integers(2)), int(rng.integers(3))
        person = rng.normal(0, 5)
        before = 50 + person + rng.normal(0, 4)
        after = 52 + 2.2 * g + 1.5 * sex + person + rng.normal(0, 4 + g)
        later = 53 + person + rng.normal(0, 5)
        other = 20 + 0.4 * person + 0.6 * g + rng.normal(0, 3)
        first = int(rng.integers(3))
        second = first if rng.random() < 0.6 else int(rng.integers(3))
        yes = [("No", "Yes")[int(rng.random() < p + 0.03 * person)] for p in (0.35, 0.5, 0.55)]
        out.writerow(["ABC"[g], "FM"[sex], f"S{site + 1}", f"{before:.4f}", f"{after:.4f}", f"{later:.4f}", f"{other:.4f}", rng.poisson(1.5 + 0.4 * g),
                      levels[first], levels[second], *yes, int(np.ceil(rng.exponential(14 + 5 * g))), ("No", "Yes")[int(rng.random() < 0.7)]])
