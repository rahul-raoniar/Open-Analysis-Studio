"""Makes data/markets.csv and data/system.csv, synthetic series for volatility, regime, threshold, count and vector models. Running it again gives the same files."""
import csv
from pathlib import Path

import numpy as np

folder = Path(__file__).parent / "data"
rng = np.random.default_rng(31)


def write(name, header, rows, digits):
    with open(folder / name, "w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(header)
        # Not in the order of time, so that the programs have to sort the rows.
        for i in rng.permutation(len(rows)):
            out.writerow([v if isinstance(v, (int, np.integer)) else f"{v:.{digits}f}" for v in rows[i]])


n = 700
calm, returns, pulse, turn, arrivals, rate, heat = [], [], [1.0, 1.0], [0.0, 0.0], [5], [5.0], []
va, vb, ea, eb, state = 1.0, 1.0, 0.0, 0.0, 0
for t in range(n):
    va = 0.1 + 0.12 * ea ** 2 + 0.78 * va
    ea = va ** 0.5 * rng.normal()
    calm.append(0.05 + ea)
    vb = 0.08 + (0.04 + 0.14 * (eb < 0)) * eb ** 2 + 0.84 * vb
    eb = vb ** 0.5 * rng.standard_t(6) * (4 / 6) ** 0.5
    returns.append(0.06 + eb)
    state = state if rng.random() < (0.97 if state == 0 else 0.93) else 1 - state
    pulse.append((0.6 if state == 0 else -0.9) + 0.3 * pulse[-1] + (0.5 if state == 0 else 1.1) * rng.normal())
    turn.append((1.0 + 0.5 * turn[-1] if turn[-2] <= 0.6 else -0.6 - 0.4 * turn[-1] + 0.2 * turn[-2]) + 0.7 * rng.normal())
    heat.append(abs(np.sin(t / 9)) + 0.5 * rng.random())
    if t:
        rate.append(1.2 + 0.3 * arrivals[-1] + 0.4 * rate[-1] + 0.8 * heat[t])
        arrivals.append(rng.poisson(rate[-1] * rng.gamma(8, 1 / 8)))
write("markets.csv", "day calm returns pulse turn arrivals heat".split(),
      [(t + 1, calm[t], returns[t], pulse[t + 2], turn[t + 2], arrivals[t], heat[t]) for t in range(n)], 5)

n = 220
A = np.array([[0.5, 0.1, 0.0], [0.2, 0.3, 0.15], [0.0, 0.25, 0.4]])
B = np.array([[0.1, 0.0, 0.1], [0.0, 0.15, 0.0], [-0.1, 0.0, 0.1]])
L = np.array([[1.0, 0, 0], [0.4, 0.8, 0], [0.2, 0.3, 0.9]])
y, w = [np.zeros(3)] * 2, np.array([10.0, 20.0, 15.0])
move = np.zeros(3)
long = []
for t in range(n):
    y.append(np.array([1.0, 0.5, 2.0]) + A @ y[-1] + B @ y[-2] + L @ rng.normal(size=3))
    gap = np.array([w[0] - 0.8 * w[1], w[2] - 0.5 * w[1]])
    move = np.array([0.1, 0.2, 0.1]) + np.array([[-0.25, 0.05], [0.1, 0.0], [0.0, -0.2]]) @ (gap - np.array([-6.0, 5.0])) + 0.2 * move + 0.6 * (L @ rng.normal(size=3))
    w = w + move
    long.append(w)
write("system.csv", "month output prices interest wages rents fares".split(),
      [(t + 1, *y[t + 2], *long[t]) for t in range(n)], 4)
