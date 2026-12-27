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

# Whether drivers gave way to a pedestrian, observed at 45 crossings, with a different number of drivers at each.
rng = np.random.default_rng(31)
sizes = rng.integers(4, 40, 45)
crossing = np.repeat(np.arange(45), sizes)
n = len(crossing)
raised = rng.choice(["Yes", "No"], 45, p=[0.4, 0.6])[crossing]
effect = rng.normal(0, 0.9, 45)[crossing]
speed = np.round(rng.normal(42, 8, n), 1)
gap = np.round(rng.gamma(4, 1.2, n), 1)
vehicle = rng.choice(["Car", "Bus", "Truck"], n, p=[0.7, 0.12, 0.18])
index = 2.6 - 0.09 * speed + 0.16 * gap - 0.6 * (vehicle == "Bus") - 0.4 * (vehicle == "Truck") + 0.7 * (raised == "Yes") + effect
yielded = rng.uniform(size=n) < 1 / (1 + np.exp(-index))
rows = [["yielded", "crossing", "approach_speed", "gap_s", "vehicle_type", "raised"]]
for i in range(n):
    rows.append(["Yes" if yielded[i] else "No", f"C{crossing[i] + 1:02d}", float(speed[i]), float(gap[i]), str(vehicle[i]), str(raised[i])])
for i in rng.choice(np.arange(1, n + 1), 6, replace=False):
    rows[i][2] = None
save("crossings", rows)

# Road sections in 40 corridors, with a count, an ordered rating and a duration for each, so that every row-based
# model can be tried with a random intercept for the corridor.
rng = np.random.default_rng(47)
sizes = rng.integers(4, 26, 40)
corridor = np.repeat(np.arange(40), sizes)
n = len(corridor)
median = rng.choice(["Yes", "No"], 40, p=[0.45, 0.55])[corridor]
traffic = np.round(rng.gamma(6, 1.5, n), 2)
curvature = np.round(rng.gamma(2, 1.2, n), 2)
surface = rng.choice(["Good", "Fair", "Poor"], n, p=[0.5, 0.3, 0.2])
length = np.round(rng.uniform(0.4, 3, n), 2)
effect = rng.normal(size=(3, 40))[:, corridor]
bad = 0.06 * traffic + 0.1 * curvature + 0.25 * (surface == "Fair") + 0.5 * (surface == "Poor") - 0.4 * (median == "Yes")
crashes = rng.poisson(length * np.exp(-0.7 + bad + 0.5 * effect[0]) * rng.gamma(2, 0.5, n))
score = -1.2 * bad + 0.8 * effect[1] + rng.logistic(size=n)
comfort = np.array(["Low", "Medium", "High", "Very high"])[np.searchsorted([-2.2, -0.7, 0.9], score)]
minutes = np.exp(3.1 + 0.8 * bad + 0.45 * effect[2] + np.log(rng.exponential(size=n)) / 1.5)
limit = rng.uniform(15, 260, n)
rows = [["corridor", "crashes", "length_km", "comfort", "clearance_min", "cleared", "traffic_thousands", "curvature", "surface", "median"]]
for i in range(n):
    rows.append([f"R{corridor[i] + 1:02d}", int(crashes[i]), float(length[i]), str(comfort[i]), float(np.round(min(minutes[i], limit[i]), 1)),
                 "Yes" if minutes[i] <= limit[i] else "No", float(traffic[i]), float(curvature[i]), str(surface[i]), str(median[i])])
for i in rng.choice(np.arange(1, n + 1), 5, replace=False):
    rows[i][7] = None
save("corridors", rows)

# Sections of 48 routes on which the effects of traffic, curvature and surface differ from route to route, with a
# yes or no, a count, an ordered rating and a duration for each, so that every row-based model can be tried with random slopes.
rng = np.random.default_rng(59)
sizes = rng.integers(6, 24, 48)
route = np.repeat(np.arange(48), sizes)
n = len(route)
median = rng.choice(["Yes", "No"], 48, p=[0.45, 0.55])[route]
traffic = np.round(rng.gamma(6, 1.5, n), 2)
curvature = np.round(rng.gamma(2, 1.2, n), 2)
surface = rng.choice(["Good", "Fair", "Poor"], n, p=[0.4, 0.3, 0.3])
length = np.round(rng.uniform(0.4, 3, n), 2)


def risk(intercept, by_traffic, by_curvature, by_surface):
    """An index in which the intercept and the effects differ between routes by these standard deviations."""
    own = rng.normal(size=(5, 48))[:, route]
    return ((0.05 + by_traffic * own[1]) * traffic + (0.12 + by_curvature * (0.8 * own[2] - 0.6 * own[0])) * curvature
            + (0.25 + by_surface * own[3]) * (surface == "Fair") + (0.5 + by_surface * (0.5 * own[3] + 0.8 * own[4])) * (surface == "Poor")
            - 0.4 * (median == "Yes") + intercept * own[0])


speeding = -1.1 + risk(0.8, 0.09, 0.35, 0.9) + rng.logistic(size=n) > 0
crashes = rng.poisson(length * np.exp(-0.9 + risk(0.5, 0.05, 0.2, 0.4)) * rng.gamma(2, 0.5, n))
score = -1.2 * risk(0.8, 0.08, 0.3, 1.0) + rng.logistic(size=n)
comfort = np.array(["Low", "Medium", "High", "Very high"])[np.searchsorted([-2.2, -0.7, 0.9], score)]
minutes = np.exp(2.9 + 0.8 * risk(0.5, 0.06, 0.22, 0.5) + np.log(rng.exponential(size=n)) / 1.5)
limit = rng.uniform(15, 260, n)
rows = [["route", "speeding", "crashes", "length_km", "comfort", "clearance_min", "cleared", "traffic_thousands", "curvature", "surface", "median"]]
for i in range(n):
    rows.append([f"T{route[i] + 1:02d}", "Yes" if speeding[i] else "No", int(crashes[i]), float(length[i]), str(comfort[i]),
                 float(np.round(max(0.1, min(minutes[i], limit[i])), 1)), "Yes" if minutes[i] <= limit[i] else "No", float(traffic[i]),
                 float(curvature[i]), str(surface[i]), str(median[i])])
for i in rng.choice(np.arange(1, n + 1), 5, replace=False):
    rows[i][8] = None
save("routes", rows)

# Trips of 1,500 different drivers on road sections, for whom the effects of curvature, grade and visibility differ, so
# that every row-based model can be tried with random parameters without a panel variable.
rng = np.random.default_rng(83)
n = 1500
curvature = np.round(rng.gamma(2, 1.2, n), 2)
grade = np.round(rng.normal(0, 2.5, n), 1)
visibility = np.round(rng.uniform(0.1, 4, n), 2)
weather = rng.choice(["Clear", "Rain", "Fog"], n, p=[0.5, 0.3, 0.2])
hours = np.round(rng.uniform(0.3, 2.5, n), 2)


def strain(size, rng):
    """An index in which each driver has coefficients of their own."""
    own = rng.normal(size=(3, n))
    return size * ((0.35 + 0.4 * own[0]) * curvature + (0.1 + 0.35 * own[1]) * grade - np.exp(-1 + 0.7 * own[2]) * visibility
                   + 0.3 * (weather == "Rain") + 0.6 * (weather == "Fog"))


braked = -0.4 + strain(2, rng) + rng.logistic(size=n) > 0
warnings = rng.poisson(hours * np.exp(0.2 + strain(0.7, rng)) * rng.gamma(3, 1 / 3, n))
comfort = np.array(["Low", "Medium", "High", "Very high"])[np.searchsorted([-2.2, -0.5, 1.1], -strain(1.6, rng) + rng.logistic(size=n))]
minutes = np.exp(2.9 + strain(0.7, rng) + np.log(rng.exponential(size=n)) / 2)
limit = rng.uniform(15, 260, n)
# Counts without extra variation, for Poisson: one with coefficients of each trip, and one with those of 300 drivers with
# five trips each. With extra variation, the simulated likelihood of Poisson has many false peaks (Docs/Maths.md, section 5).
driver = np.arange(n) % 300
counts = np.random.default_rng(84)
stops = counts.poisson(hours * np.exp(0.3 + strain(0.35, counts)))
own = counts.normal(size=(2, 300))[:, driver]
alerts = counts.poisson(hours * np.exp(-0.2 + 0.4 * own[0] + (0.1 + 0.12 * own[1]) * curvature + 0.05 * grade - 0.1 * visibility + 0.3 * (weather == "Fog")))
rows = [["braked", "warnings", "hours", "comfort", "minutes", "arrived", "curvature", "grade", "visibility", "weather", "driver", "stops", "alerts"]]
for i in range(n):
    rows.append(["Yes" if braked[i] else "No", int(warnings[i]), float(hours[i]), str(comfort[i]),
                 float(np.round(max(0.1, min(minutes[i], limit[i])), 1)), "Yes" if minutes[i] <= limit[i] else "No", float(curvature[i]),
                 float(grade[i]), float(visibility[i]), str(weather[i]), f"D{driver[i] + 1:03d}", int(stops[i]), int(alerts[i])])
for i in rng.choice(np.arange(1, n + 1), 5, replace=False):
    rows[i][6] = None
save("trips", rows)

# Six trips each of 200 commuters, who chose a car, a bus or a train, with constants and an effect of distance that differ between
# commuters. For the choice of road, every trip has coefficients of its own. For the multinomial logit with random parameters.
rng = np.random.default_rng(97)
people, n = 200, 1200
person = np.repeat(np.arange(people), 6)
distance = np.round(rng.gamma(3, 3, n), 1)
income = np.round(rng.normal(45, 12, people), 1)[person]
weather = rng.choice(["Clear", "Rain", "Snow"], n, p=[0.5, 0.3, 0.2])
card = rng.choice(["Yes", "No"], people, p=[0.4, 0.6])[person]
own = rng.normal(size=(3, people))[:, person]


def choose(names, first, second):
    """The category with the highest utility, where the utility of the base has no fixed part."""
    noise = rng.gumbel(size=(3, n))
    return np.array(names)[np.argmax(np.stack([noise[0], first + noise[1], second + noise[2]]), axis=0)]


mode = choose(["Car", "Bus", "Train"],
              1.2 + 1.1 * own[0] - 0.05 * distance - 0.03 * income + 0.4 * (weather == "Rain") + 0.7 * (weather == "Snow") + 1.0 * (card == "Yes"),
              -0.9 + 1.2 * (0.5 * own[0] + 0.87 * own[1]) + (0.09 + 0.12 * own[2]) * distance - 0.01 * income
              + 0.3 * (weather == "Rain") + 1.0 * (weather == "Snow") + 0.8 * (card == "Yes"))
each = rng.normal(size=(2, n))
road = choose(["Highway", "Arterial", "Local"],
              0.8 + (-0.12 + 0.3 * each[0]) * distance + 0.01 * income + 0.5 * (weather == "Snow") - 0.2 * (card == "Yes"),
              1.3 + (-0.25 + 0.3 * (0.6 * each[0] + 0.8 * each[1])) * distance - 0.01 * income + 0.4 * (weather == "Rain") + 0.2 * (card == "Yes"))
rows = [["person", "mode", "road", "distance_km", "income_thousands", "weather", "travel_card"]]
for i in range(n):
    rows.append([f"P{person[i] + 1:03d}", str(mode[i]), str(road[i]), float(distance[i]), float(income[i]), str(weather[i]), str(card[i])])
for i in rng.choice(np.arange(1, n + 1), 5, replace=False):
    rows[i][3] = None
save("commutes", rows)
