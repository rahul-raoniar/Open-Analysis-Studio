"""Reference results from Python for negative binomial-Lindley counts with random effects and random parameters (Docs/Maths.md, section 19).
Prints key,value pairs.

The integral over the groups is that of validate_slopes.py, and the search and the draws are those of validate_random.py and placed.py. Each
row is averaged over the Lindley variable by Gauss-Legendre points, for a fine row of indices, with splines of degree 7 between them. The app
sums evenly over the logarithm of that variable, and R averages over the gamma variable of the negative binomial instead.
Usage: validate_lindley.py <data folder> [names of models]
"""
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.special as sp
from scipy.interpolate import make_interp_spline

import validate_slopes
import validate_zero_inflated_parameters as inflated
from placed import Placing

BOTH, COUNT = {"Constant": "normal", "age_score": "normal"}, ["age_score", "plan"]
# Variables with random slopes, random intercept, correlated.
EFFECTS = {"nblindley.clinics": ([], True, True), "nblindley.clinics.slope": (["age_score"], True, True),
           "nblindley.clinics.independent": (["age_score"], True, False), "nblindley.clinics.alone": (["age_score"], False, True)}
# As in validate_zero_inflated_parameters.py.
PARAMETERS = {
    "nblindley.clinics.parameters": (True, True, True, COUNT, [], BOTH, False),
    "nblindley.clinics.correlated": (True, True, True, COUNT, [], BOTH, True),
    "nblindley.clinics.bounded": (True, True, True, COUNT, [], {"Constant": "uniform", "age_score": "triangular"}, False),
    "nblindley.clinics.single": (True, False, True, COUNT, [], {"age_score": "normal"}, False),
    "nblindley.clinics.halton": (True, True, False, COUNT, [], {"Constant": "normal"}, False),
}


class Rows:
    """The log-probability of a count and its derivatives in the index and in log alpha."""
    LOW, HIGH = -20, 12
    places = np.arange(LOW, HIGH + 0.01, 0.1)

    def __init__(self):
        # In v = sqrt(epsilon) the integrand is smooth from 0 on. Large counts with a small mean need a longer reach.
        x, w = np.polynomial.legendre.leggauss(80)
        ends = np.array([0, 1e-6, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 1, 2, 4, 8, 16])
        v = np.concatenate([a + (b - a) * (x + 1) / 2 for a, b in zip(ends, ends[1:])])
        weight = np.concatenate([(b - a) / 2 * w for a, b in zip(ends, ends[1:])])
        self.u = 2 * np.log(v)
        self.w = np.log(weight * 2 * v * 2 / (1 + np.sqrt(2)) * (1 + v * v)) - np.sqrt(2) * v * v
        self.known = {}

    def exact(self, y, eta, log_alpha):
        a, index = np.exp(-log_alpha), eta[:, None] + self.u
        none, one = sp.log_expit(-index - log_alpha), sp.expit(-index - log_alpha)
        T = self.w + sp.gammaln(y + a) - sp.gammaln(a) - sp.gammaln(y + 1) + a * none + y * sp.log_expit(index + log_alpha)
        value = sp.logsumexp(T, axis=1)
        share = np.exp(T - value[:, None])
        by_eta = y * one - a * (1 - one)
        by_alpha = -a * (sp.digamma(y + a) - sp.digamma(a) + none + 1 - (y + a) * one / a)
        return np.column_stack([value, (share * by_eta).sum(1), (share * by_alpha).sum(1)])

    def spline(self, y, log_alpha):
        key = y, log_alpha
        if key not in self.known:
            if len(self.known) > 600:
                self.known.clear()
            self.known[key] = make_interp_spline(self.places, self.exact(y, self.places, log_alpha), 7)
        return self.known[key]

    def at(self, y, eta, log_alpha):
        """For counts y, with one row of eta for each or one count for all; the three functions come first."""
        y = np.broadcast_to(np.asarray(y, float).ravel(), len(eta))
        result = np.full((3, *eta.shape), np.nan)
        if not abs(log_alpha) < 6:
            return result
        inner = np.clip(eta, self.LOW, self.HIGH)
        for count in np.unique(y):
            own = y == count
            result[:, own] = np.moveaxis(self.spline(count, float(log_alpha))(inner[own]), -1, 0)
        result[0] += (eta - inner) * result[1]  # beyond the table a straight line, for trial steps
        return result


class Effects(validate_slopes.Model):
    references = {"plan": "Basic"}

    def __init__(self, folder, model, slopes, intercept, correlated):
        with open(os.path.join(folder, "clinic_visits.csv")) as f:
            table = list(csv.DictReader(f))
        column = lambda v: np.array([r[v] for r in table])
        self.model, self.n, self.q, self.table = model, len(table), 1, Rows()
        self.is_binary = self.is_ordered = self.is_duration = False
        self.is_count = True
        self.names, self.group = np.unique(column("clinic"), return_inverse=True)
        assert np.all(np.diff(self.group) >= 0)
        self.first = np.searchsorted(self.group, np.arange(len(self.names)))
        self.y, self.offset = column("visits").astype(float), np.log(column("months").astype(float))
        self.X = np.column_stack([np.ones(self.n), column("age_score").astype(float), column("plan") == "Plus"])
        self.labels, self.blocks, self.x = ["Constant", "age_score", "plan=Plus"], {"age_score": [1], "plan": [2]}, np.array([[1, 0.5, 1]])
        self.random = ([0] if intercept else []) + [1] * len(slopes)
        self.slopes, self.correlated = slopes, correlated

    def log_count(self, y, eta, r):
        return self.table.at(y, eta, r[0])[0]

    def score(self, eta, r):
        _, first, by_alpha = self.table.at(self.y, eta, r[0])
        return first, [by_alpha]


class Parameters(inflated.Inflated):
    has_zeros = False

    def __init__(self, *arguments):
        super().__init__(*arguments)
        self.T, self.s, self.q, self.table = self.T[:, :0], 0, 1, Rows()

    def share(self, g, T):
        return np.zeros(len(T))

    def counts(self, y, eta, r):
        return self.table.at(y, eta, r[0])[0]

    def rows(self, eta, r):
        return self.counts(self.y, eta, r)

    def score(self, eta, r):
        _, first, by_alpha = self.table.at(self.y, eta, r[0])
        return first, [by_alpha]

    def best(self, columns, random, apart=False):
        return super(inflated.Inflated, self).best(columns, random, apart)


class Placed(Placing, Parameters):
    def __init__(self, *arguments):
        super().__init__(*arguments)
        self.prepare(inflated.validate_random.DRAWS)


def run(name):
    if name in EFFECTS:
        return validate_slopes.report(sys.argv[1], name, "negativeBinomialLindley", *EFFECTS[name], Effects)
    return inflated.report(sys.argv[1], name, PARAMETERS[name], (Parameters, Placed))


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        for lines in pool.map(run, sys.argv[2:] or [*EFFECTS, *PARAMETERS]):
            print("\n".join(lines), flush=True)
