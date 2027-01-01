"""The proportional hazards test of the package lifelines beside that of the app. Usage: PYTHONPATH=<folder of packages> python3 packages_checks.py

lifelines tests each coefficient with the approximation of Grambsch & Therneau (1994), which takes the variance to be the same at every event.
Its numbers therefore lie near those of the app, which uses the variance at each event, and are not equal to them.
"""
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test

d = pd.read_csv("data/incidents.csv")
d = d.dropna(subset=["duration_min", "cleared", "lanes_blocked", "response_min", "incident_type", "truck_involved"])
x = pd.DataFrame({"time": d.duration_min, "event": (d.cleared == "Yes").astype(int), "lanes_blocked": d.lanes_blocked, "response_min": d.response_min,
                  **{f"incident_type={v}": (d.incident_type == v).astype(float) for v in sorted(set(d.incident_type) - {"Breakdown"})},
                  "truck_involved=Yes": (d.truck_involved == "Yes").astype(float)})
fit = CoxPHFitter().fit(x, "time", "event")
print(proportional_hazard_test(fit, x, time_transform="km").summary)
