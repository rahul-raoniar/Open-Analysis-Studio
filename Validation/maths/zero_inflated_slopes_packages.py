"""Section 15 of Docs/Maths.md compared with R packages: writes simulated data and the maximum likelihood estimates of (170).
    python3 zero_inflated_slopes_packages.py <folder>;  Rscript zero_inflated_slopes_packages.R <folder>
"""
import sys
from multiprocessing import Pool

import numpy as np

from zero_inflated_slopes_fits import CASES, fit, simulate

GROUPS = 100
NAMES = ["count: constant", "count: x1", "count: x2", "zeros: constant", "zeros: z1"]


def run(number):
    seed = 7000 + number
    y, X, Z, group = simulate(seed, CASES[number], GROUPS)
    rows = np.column_stack([group, y, X[:, 1:], Z[:, 1:]])
    np.savetxt(f"{sys.argv[1]}/data{number + 1}.csv", rows, delimiter=",", header="g,y,x1,x2,z1", comments="", fmt="%.17g")
    edge, _, at, _, se, value = fit((seed, number, GROUPS))
    names = NAMES + [f"{part}: {k}" for part, n in (("count", CASES[number][1]), ("zeros", CASES[number][2]))
                     for k in (["log sd intercept"] if n == 1 else ["log sd intercept", "log sd slope", "atanh correlation"] if n == 2 else [])]
    with open(f"{sys.argv[1]}/own{number + 1}.csv", "w") as f:
        print("name,estimate,se", f"loglik,{value:.10f},NA", *(f"{n},{a:.10f},{s:.10f}" for n, a, s in zip(names, at, se)), sep="\n", file=f)
    return CASES[number][0], edge, value


if __name__ == "__main__":
    with Pool(4) as pool:
        for line in pool.imap(run, range(len(CASES))):
            print(*line, flush=True)
