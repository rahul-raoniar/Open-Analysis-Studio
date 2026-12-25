"""Creates the synthetic workbooks for the count, survival and mixed-effects models.

The data are simulated, not real. Each .csv holds the same values as its .xlsx.
"""
import csv
import os

import numpy as np
import openpyxl

here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def save(name, rows):
    book = openpyxl.Workbook()
    for row in rows:
        book.active.append(row)
    book.save(os.path.join(here, name + ".xlsx"))
    with open(os.path.join(here, name + ".csv"), "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([["NA" if v is None else v for v in row] for row in rows])


# Crash counts on 500 road segments of different length, overdispersed.
rng = np.random.default_rng(3)
n = 500
length = np.round(rng.uniform(0.2, 4, n), 2)
aadt = np.round(np.exp(rng.normal(9, 0.6, n)))
curve = np.round(rng.gamma(2, 1.5, n), 1)
surface = rng.choice(["Dry", "Wet", "Poor"], n, p=[0.5, 0.3, 0.2])
shoulder = rng.choice(["Yes", "No"], n)
mu = length * np.exp(-6.2 + 0.65 * np.log(aadt) + 0.08 * curve + 0.25 * (surface == "Wet")
                     + 0.5 * (surface == "Poor") - 0.3 * (shoulder == "Yes"))
crashes = rng.poisson(mu * rng.gamma(1 / 0.6, 0.6, n))
rows = [["crashes", "length_km", "aadt_thousands", "curvature", "surface", "shoulder"]]
for i in range(n):
    rows.append([int(crashes[i]), float(length[i]), float(aadt[i]) / 1000, float(curve[i]), str(surface[i]), str(shoulder[i])])
for i in rng.choice(np.arange(1, n + 1), 5, replace=False):
    rows[i][3] = None
save("segments", rows)

# Incident durations in whole minutes (so there are ties), some still open when observation stopped.
rng = np.random.default_rng(5)
n = 400
lanes = rng.integers(0, 4, n)
response = np.round(rng.gamma(3, 4, n), 1)
kind = rng.choice(["Breakdown", "Crash", "Debris"], n, p=[0.5, 0.35, 0.15])
truck = rng.choice(["Yes", "No"], n, p=[0.3, 0.7])
scale = np.exp(3 + 0.18 * lanes + 0.02 * response + 0.45 * (kind == "Crash") - 0.4 * (kind == "Debris") + 0.3 * (truck == "Yes"))
time = scale * rng.weibull(1.5, n)
limit = rng.uniform(20, 180, n)
rows = [["duration_min", "cleared", "lanes_blocked", "response_min", "incident_type", "truck_involved"]]
for i in range(n):
    rows.append([int(max(1, np.ceil(min(time[i], limit[i])))), "Yes" if time[i] <= limit[i] else "No", int(lanes[i]),
                 float(response[i]), str(kind[i]), str(truck[i])])
for i in rng.choice(np.arange(1, n + 1), 6, replace=False):
    rows[i][3] = None
save("incidents", rows)

# Speeds of vehicles measured at 40 sites, with a different number at each.
rng = np.random.default_rng(8)
rows = [["speed", "site", "headway_s", "vehicle_type", "speed_limit", "camera"]]
for s in range(40):
    site_limit, camera, effect = int(rng.choice([50, 60, 80, 100])), str(rng.choice(["Yes", "No"])), rng.normal(0, 4)
    for _ in range(int(rng.integers(5, 26))):
        headway, vehicle = round(float(rng.gamma(2, 2)), 1), str(rng.choice(["Car", "Truck", "Motorcycle"], p=[0.7, 0.2, 0.1]))
        speed = (12 + 0.85 * site_limit - 3 * (camera == "Yes") + 0.4 * headway - 5 * (vehicle == "Truck")
                 + 3 * (vehicle == "Motorcycle") + effect + rng.normal(0, 6))
        rows.append([round(float(speed), 1), f"S{s + 1:02d}", headway, vehicle, site_limit, camera])
for i in rng.choice(np.arange(1, len(rows)), 5, replace=False):
    rows[i][2] = None
save("sites", rows)

# Counts at 450 intersections: `angle_crashes` has extra zeros, and `near_misses` follows a
# Conway-Maxwell-Poisson distribution whose dispersion differs between signalised and other sites.
rng = np.random.default_rng(23)
n = 450
years = rng.integers(2, 7, n)
vehicles = np.round(np.exp(rng.normal(2.6, 0.45, n)), 1)
speed = rng.choice([40, 50, 60, 80], n)
signal = rng.choice(["Yes", "No"], n, p=[0.45, 0.55])
lighting = rng.choice(["Good", "Fair", "Poor"], n, p=[0.5, 0.3, 0.2])
mu = years * np.exp(-2.1 + 0.05 * vehicles + 0.012 * speed - 0.4 * (signal == "Yes") + 0.3 * (lighting == "Poor"))
extra = 1 / (1 + np.exp(-(0.6 - 0.09 * vehicles + 0.8 * (signal == "Yes"))))
angle = np.where(rng.uniform(size=n) < extra, 0, rng.poisson(mu * rng.gamma(1 / 0.35, 0.35, n)))
centre = np.exp(0.4 + 0.035 * vehicles + 0.008 * speed - 0.25 * (signal == "Yes"))  # lambda^(1/nu), close to the mean
nu = np.exp(-0.45 + 0.9 * (signal == "Yes") + 0.02 * (vehicles - 14))
support = np.arange(400)
log_factorial = np.cumsum(np.log(np.maximum(support, 1)))
near = []
for i in range(n):
    w = nu[i] * (support * np.log(centre[i]) - log_factorial)
    w = np.exp(w - w.max())
    near.append(int(rng.choice(support, p=w / w.sum())))
rows = [["angle_crashes", "near_misses", "years", "vehicles_thousands", "approach_speed", "signal", "lighting"]]
for i in range(n):
    rows.append([int(angle[i]), near[i], int(years[i]), float(vehicles[i]), int(speed[i]), str(signal[i]), str(lighting[i])])
for i in rng.choice(np.arange(1, n + 1), 4, replace=False):
    rows[i][3] = None
save("intersections", rows)
