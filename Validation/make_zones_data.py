"""Makes data/zones.csv: 30 school zones in 10 districts over ten quarters, of which 12 get speed cameras in July 2022. Made up."""
import csv
import sys
import numpy as np

random = np.random.default_rng(9117)
zones, quarters, start = 30, 10, 6
district = np.arange(zones) // 3
treated = np.isin(np.arange(zones), random.permutation(zones)[:12])
# Differences between zones, which are larger where cameras are put up, and shocks that all zones share.
level, size = random.normal(size=zones) + 0.5 * treated, random.normal(size=10)
shock = 0.3 * random.normal(size=quarters)
length = np.round(0.4 + 1.6 * random.random(zones), 2)
with open(sys.argv[1], "w", newline="") as f:
    out = csv.writer(f, lineterminator="\n")
    out.writerow(["zone", "district", "quarter", "period", "cameras", "length", "traffic", "speed", "crashes", "injury"])
    for z in range(zones):
        for q in range(quarters):
            on = treated[z] and q >= start
            traffic = round(8 + 1.5 * level[z] + 0.2 * q + random.normal(), 1)
            speed = 42 + 1.8 * level[z] + 0.8 * size[district[z]] + shock[q] - 0.1 * q - 3 * on - 0.2 * traffic + 1.2 * random.normal()
            mean = length[z] * np.exp(0.3 + 0.35 * level[z] + 0.04 * traffic + 0.5 * shock[q] - 0.45 * on)
            # Without a crash in one of the zones, so that it has to be left out if every zone has its own level.
            crashes = 0 if z == 17 else random.poisson(mean * random.gamma(4, 1 / 4))
            injury = random.random() < 1 / (1 + np.exp(0.4 - 0.6 * level[z] - 0.05 * traffic + 1.1 * on))
            # A few gaps.
            values = [f"{speed:.1f}", crashes, "yes" if injury else "no"] if (z, q) not in [(4, 2), (11, 8)] else ["", "", ""]
            out.writerow([f"Z{z + 1:02d}", f"D{district[z] + 1:02d}", f"{2021 + q // 4}-{3 * (q % 4) + 1:02d}-01", "after" if q >= start else "before",
                          "yes" if treated[z] else "no", length[z], traffic, *values])
