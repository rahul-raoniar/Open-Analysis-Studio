"""Compares the engine with R and Python, prints the table, and fails on any mismatch.

Two numbers agree if they differ by at most 1e-6, or 1e-6 relative for values above 1.
Values below 1e-3 must also agree to 1e-6 relative, so tiny coefficients are really tested.
Correlations have a fixed scale from -1 to 1, so one that happens to be near zero needs no more than 1e-6.
"""
import csv
import math
import sys

TOLERANCE = 1e-6


def load(path):
    with open(path) as f:
        return {k: float(v) for k, v in csv.reader(f)}


def error(a, b, key=""):
    size = max(abs(a), abs(b))
    if size == 0:
        return 0.0
    difference = abs(a - b)
    return difference / size if size > 1 or (size < 1e-3 and "[cor " not in key) else difference


r, python = load(sys.argv[1]), load(sys.argv[2])
engines = {name: load(path) for name, path in (a.split("=") for a in sys.argv[3:])}
failures = 0
print(f"{'quantity':<58}{'R':>20}{'Python':>20}{'App engine':>20}  {'worst error':>11}")
first = next(iter(engines.values()))
for key in r | python | first:
    present = all(key in s for s in (r, python, *engines.values()))
    worst = max((error(e[key], ref[key], key) for e in engines.values() for ref in (r, python)),
                default=0) if present else math.inf
    ok = worst <= TOLERANCE
    failures += not ok
    cells = "".join(f"{s[key]:>20.10g}" if key in s else f"{'absent':>20}" for s in (r, python, first))
    print(f"{key:<58}{cells}  {worst:>11.1e}{'' if ok else '  MISMATCH'}")
print(f"\n{len(r | python | first)} quantities, {failures} mismatches. "
      f"Worst error is over all engine runs: {', '.join(engines)}.")
sys.exit(failures > 0)
