"""Reference results from Python for linear regression with random parameters (Docs/Maths.md, section 21). Prints key,value pairs.

The search, the draws and what is reported are those of validate_random.py and placed.py. Without random coefficients the model is solved by
least squares. The parameter of the error is -log of its standard deviation here, and log of it in the app.
Usage: validate_linear_parameters.py <data folder> [names of models]
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import validate_random
from placed import Placing

NUMBERS = ["practice", "sleep", "noise", "breaks", "difficulty"]
validate_random.DATA["scores"] = dict(vars=NUMBERS + ["tutor"], refs={"tutor": "No"}, at={**dict(zip(NUMBERS, (1, 0.5, -1, 0.5, 1))), "tutor": "Yes"},
                                      panel="student", binary="tutor", count="score", time="score", ended="tutor")
SIX = {v: "normal" for v in ["Constant"] + NUMBERS}
MIXED = {**SIX, "practice": "triangular", "sleep": "positive", "noise": "uniform"}
BOTH = {"Constant": "normal", "curvature": "normal"}
CASES = [
    ("linear.routes", "routes", BOTH, False),
    ("linear.routes.correlated", "routes", BOTH, True),
    ("linear.routes.bounded", "routes", {"Constant": "uniform", "curvature": "triangular"}, False),
    ("linear.routes.category", "routes", {"Constant": "normal", "surface": "normal"}, False),
    ("linear.trips", "trips", {"curvature": "normal", "grade": "normal"}, False),
    ("linear.scores.six", "scores", SIX, False),
    ("linear.scores.mixed", "scores", MIXED, True)]


class Rows(validate_random.Simulated):
    def __init__(self, *arguments):
        super().__init__(*arguments)
        self.q, self.outcome = 1, self.t
        self.unit = self.outcome.std()

    def rows(self, eta, r):
        e = np.exp(r[0]) * (self.outcome[:, None] - eta)
        return r[0] - np.log(2 * np.pi) / 2 - e * e / 2

    def score(self, eta, r):
        e = np.exp(r[0]) * (self.outcome[:, None] - eta)
        return np.exp(r[0]) * e, [1 - e * e]

    def best(self, columns, random, apart=False):
        if random:
            return super().best(columns, random, apart)
        b, squares = np.linalg.lstsq(self.X[:, list(columns)], self.outcome, rcond=None)[:2]
        r = -np.log(squares[0] / self.n) / 2
        return np.append(b, r), self.n * (r - np.log(2 * np.pi) / 2 - 0.5)


class Linear(Placing, Rows):
    def __init__(self, *arguments):
        super().__init__(*arguments)
        self.prepare(validate_random.DRAWS)


def run(case):
    name, data, random, correlated = case
    validate_random.DRAWS = 512
    return validate_random.report(sys.argv[1], name, data, "linear", random, correlated, Linear)


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        for lines in pool.map(run, [c for c in CASES if len(sys.argv) < 3 or c[0] in sys.argv[2:]]):
            print("\n".join(lines), flush=True)
