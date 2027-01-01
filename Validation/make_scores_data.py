"""Writes data/scores.csv: invented scores of students in eight tests each, for linear regression with six random parameters.

The effects of the numbers differ between students, and the error is normal. All variables except the score are near 0 with a spread near 1.
"""
import csv
import os

import numpy as np

rng = np.random.default_rng(20270101)
STUDENTS, TESTS = 220, 8
names = ["practice", "sleep", "noise", "breaks", "difficulty"]
student = np.repeat(np.arange(STUDENTS), TESTS)
x = rng.normal(size=(len(student), 5))
tutor = rng.random(len(student)) < 0.4
z = rng.normal(size=(STUDENTS, 6))
constant = 60 + 7 * z[:, 0]
effects = np.column_stack([
    4 + 2 * np.sqrt(6) * (rng.random(STUDENTS) + rng.random(STUDENTS) - 1),
    np.exp(0.9 + 0.6 * (0.5 * z[:, 0] + np.sqrt(0.75) * z[:, 2])),
    -2 + 2 * np.sqrt(3) * (2 * rng.random(STUDENTS) - 1),
    1 + 2 * z[:, 4],
    -5 + 2.5 * (-0.4 * z[:, 0] + np.sqrt(0.84) * z[:, 5])])
score = constant[student] + (x * effects[student]).sum(1) + 3 * tutor + 5 * rng.normal(size=len(student))
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "scores.csv"), "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["student", "score", *names, "tutor"])
    for i, s in enumerate(student):
        w.writerow([f"S{s + 1:03d}", f"{score[i]:.1f}", *(f"{v:.2f}" for v in x[i]), "Yes" if tutor[i] else "No"])
