"""Reference results from Python for random parameters with placed draws (Docs/Maths.md, section 10). Prints key,value pairs.

The models and what is reported are those of validate_random.py and validate_multinomial.py; the draws are those of placed.py.
Usage: validate_placed.py <data folder> [names of models]
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.special import log_softmax

import probit_rows
import validate_multinomial
import validate_random
from placed import Placing

SIX = ["price_change", "distance_km", "wait_10min", "discount", "crowding"]
TEN = SIX + ["temperature", "music", "light", "noise"]
AT = {"price_change": 0.5, "distance_km": 1, "wait_10min": 0.5, "discount": 1, "crowding": -0.5, "temperature": 0.5, "music": 1, "light": -1, "noise": 0.5,
      "weekend": "Yes"}
shared = dict(file="visits", refs={"weekend": "No"}, at=AT, panel="customer", binary="bought", count="items", exposure="hours", time="minutes", ended="finished")
validate_random.DATA["visits"] = dict(vars=SIX + ["weekend"], **shared)
validate_random.DATA["visits.messages"] = {**validate_random.DATA["visits"], "count": "messages"}
validate_random.DATA["visits.many"] = dict(vars=TEN, **{**shared, "refs": {}})
normal = lambda names: {v: "normal" for v in ["Constant"] + names}
MIXED = {"Constant": "normal", "price_change": "triangular", "distance_km": "negative", "wait_10min": "uniform", "discount": "normal", "crowding": "normal"}
# Name, draws, then the arguments of the report.
CASES = [
    ("logit.visits.six", 512, "visits", "logit", normal(SIX), False),
    ("logit.visits.ten", 512, "visits.many", "logit", normal(TEN), False),
    ("poisson.visits.correlated", 512, "visits", "poisson", normal(SIX), True),
    ("negativeBinomial.visits.six", 512, "visits.messages", "negativeBinomial", normal(SIX), False),
    ("orderedLogit.visits.six", 512, "visits", "orderedLogit", normal(SIX), False),
    ("weibull.visits.mixed", 512, "visits", "weibull", MIXED, True),
    ("probit.trips.placed", 1024, "trips", "probit", {"curvature": "normal", "grade": "normal"}, False)]
CHOICES = [
    ("paid.six", 512, "paid", True, {(c, v): "normal" for c in ("Kiosk", "Phone") for v in ("Constant", "price_change", "discount")}, False)]
PROBITS = [
    ("probit.paid", 512, "paid", True, {("Kiosk", "Constant"): "normal", ("Phone", "Constant"): "normal", ("Phone", "price_change"): "normal"}, False)]


class Placed(Placing, validate_random.Simulated):
    def __init__(self, *arguments):
        super().__init__(*arguments)
        self.prepare(validate_random.DRAWS)


class PlacedChoice(Placing, validate_multinomial.Choice):
    def __init__(self, *arguments):
        super().__init__(*arguments)
        self.prepare(validate_random.DRAWS)

    def rows_of(self, p, columns, random):
        base, category = np.zeros((self.n, 3)), np.array([j // self.width + 1 for j in random])
        for j, b in zip(columns, p):
            if j not in random:
                base[:, j // self.width + 1] += self.X[:, j] * b
        Z, own = self.X[:, random], np.arange(self.n)

        def logs(part):
            eta = np.repeat(base[:, None], part.shape[1], axis=1)
            for a, c in enumerate(category):
                eta[:, :, c] += Z[:, [a]] * part[self.group][:, :, a]
            return eta if self.is_probit else log_softmax(eta, axis=2)

        def value(part):
            total = np.zeros((self.units, part.shape[1]))
            at = logs(part)
            np.add.at(total, self.group, probit_rows.probit(at[:, :, 1:], self.choice[:, None])[0] if self.is_probit else at[own, :, self.choice])
            return total

        def derivatives(part):
            G, H = np.zeros((self.units, len(random))), np.zeros((self.units, len(random), len(random)))
            if self.is_probit:
                _, g, bend = probit_rows.probit(logs(part[:, None])[:, 0, 1:], self.choice, True)
                np.add.at(G, self.group, Z * g[:, category - 1])
                np.add.at(H, self.group, -Z[:, :, None] * Z[:, None, :] * bend[:, category - 1][:, :, category - 1])
                return G, H
            share = np.exp(logs(part[:, None])[:, 0])[:, category]
            np.add.at(G, self.group, Z * ((self.choice[:, None] == category) - share))
            same = category[:, None] == category
            np.add.at(H, self.group, Z[:, :, None] * Z[:, None, :] * (share[:, :, None] * (same - share[:, None, :])))
            return G, H
        return value, derivatives


class PlacedProbit(PlacedChoice):
    is_probit = True


def run(case):
    name, draws, *rest = case
    validate_random.DRAWS = validate_multinomial.DRAWS = draws
    if name.startswith("probit.paid"):
        validate_multinomial.SOURCE, validate_multinomial.OUTCOMES = ("visits.csv", "customer"), {"paid": ["Till", "Kiosk", "Phone"]}
        validate_multinomial.VARIABLES, validate_multinomial.REFERENCES = ["price_change", "discount", "weekend"], {"weekend": "No"}
        validate_multinomial.AT = AT
        return validate_multinomial.report(sys.argv[1], name, *rest, maker=PlacedProbit)
    if name.startswith("paid"):
        validate_multinomial.SOURCE = "visits.csv", "customer"
        validate_multinomial.VARIABLES, validate_multinomial.REFERENCES = SIX + ["weekend"], {"weekend": "No"}
        validate_multinomial.AT, validate_multinomial.OUTCOMES = AT, {"paid": ["Till", "Kiosk", "Phone"]}
        return validate_multinomial.report(sys.argv[1], name, *rest, maker=PlacedChoice)
    return validate_random.report(sys.argv[1], name, *rest, maker=Placed)


if __name__ == "__main__":
    with ProcessPoolExecutor(max(2, os.cpu_count() - 4)) as pool:
        for lines in pool.map(run, [c for c in CASES + CHOICES + (PROBITS if len(sys.argv) > 2 else []) if len(sys.argv) < 3 or c[0] in sys.argv[2:]]):
            print("\n".join(lines), flush=True)
