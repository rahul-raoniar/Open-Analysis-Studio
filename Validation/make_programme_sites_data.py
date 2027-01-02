"""Makes data/programme_sites.csv: 90 road sites over four years before and three after, of which 20 with many crashes get a safety programme in 2022. Made up."""
import csv
import sys
import numpy as np

random = np.random.default_rng(4471)
sites, years, start = 90, 7, 4
volume = np.round(random.normal(9, 0.5, sites), 3)
terrain = random.choice(["flat", "hilly", "steep"], sites, p=[0.5, 0.3, 0.2])
length = np.round(0.5 + 2 * random.random(sites), 2)
level = random.gamma(2.5, 1 / 2.5, sites)
change = np.array([0, 0.1, -0.05, 0.05, 0.15, 0.2, 0.1])
months = np.full((sites, years), 12)
months[random.random((sites, years)) < 0.08] = 6
base = length * np.exp(-5.2 + 0.6 * volume + 0.3 * (terrain == "hilly") + 0.6 * (terrain == "steep"))
mean = base[:, None] * np.exp(change) * months / 12 * level[:, None]
before = random.poisson(mean[:, :start])
# The sites with the most crashes are chosen, which is what makes their counts fall again by themselves.
chosen = np.isin(np.arange(sites), np.argsort(-before.sum(axis=1), kind="stable")[:20])
after = random.poisson(mean[:, start:] * np.where(chosen, 0.75, 1)[:, None])
counts = np.hstack([before, after])
# What an invented model from elsewhere expects.
given = np.round(length[:, None] * np.exp(-5.0 + 0.6 * volume)[:, None] * months / 12 * np.where(np.arange(years) >= start, 1.1, 1), 4)
with open(sys.argv[1], "w", newline="") as f:
    out = csv.writer(f, lineterminator="\n")
    out.writerow(["site", "year", "period", "programme", "months", "length", "log_volume", "terrain", "expected", "crashes"])
    for s in range(sites):
        for y in range(years):
            # A gap, a site without rows after the start in each group.
            if (s == np.flatnonzero(chosen)[3] or s == np.flatnonzero(~chosen)[5]) and y >= start:
                continue
            out.writerow([f"S{s + 1:02d}", 2018 + y, "after" if y >= start else "before", "yes" if chosen[s] else "no", months[s, y], length[s], volume[s], terrain[s], given[s, y],
                          "" if (s, y) in [(7, 2), (40, 5)] else counts[s, y]])
