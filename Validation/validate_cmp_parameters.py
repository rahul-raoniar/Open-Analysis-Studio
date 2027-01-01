"""Reference results from Python for CMP models with random parameters (Docs/Maths.md, section 18). Prints key,value pairs.

The search and the draws are those of validate_random.py and placed.py, and the distribution is the table of validate_cmp_groups.py.
Usage: validate_cmp_parameters.py <data folder> [names of models]
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.special as sp

import validate_zero_inflated_parameters as inflated
from placed import Placing
from validate_cmp_groups import Table
from validate_random import Simulated

BOTH, COUNT = {"Constant": "normal", "demand_score": "normal"}, ["demand_score", "helper"]
# Outcome, then as in validate_zero_inflated_parameters.py: False, groups, placed draws, variables of the counts and of the dispersion,
# distributions, correlated.
CASES = {
    "cmp.meals.parameters": ("meals", False, True, True, COUNT, [], BOTH, False),
    "cmp.meals.correlated": ("meals", False, True, True, COUNT, [], BOTH, True),
    "cmp.spills.parameters": ("spills", False, True, True, COUNT, [], BOTH, False),
    "hcmp.meals.parameters": ("meals", False, True, True, COUNT, ["helper"], BOTH, False),
    "cmp.meals.bounded": ("meals", False, True, True, COUNT, [], {"Constant": "uniform", "demand_score": "triangular"}, False),
    "cmp.meals.lognormal": ("meals", False, True, True, COUNT, [], {"Constant": "normal", "demand_score": "positive"}, False),
    "cmp.meals.single": ("meals", False, False, True, COUNT, [], {"demand_score": "normal"}, False),
    "cmp.spills.halton": ("spills", False, True, False, COUNT, [], {"Constant": "normal"}, False),
}
RANGES, TABLES = {"meals": (-0.7, 1.8), "spills": (-1.8, 1.0)}, {}


class Steady(inflated.Inflated):
    file, exposure, panel, refs, chosen, amount = "kitchens.csv", "days", "kitchen", {"helper": "No"}, {"demand_score": 1.2, "helper": "Yes"}, 2
    has_zeros, is_poisson = False, False

    def __init__(self, *arguments):
        super().__init__(*arguments)
        self.last = None

    def share(self, g, T):
        return np.zeros(len(T))

    def functions(self, eta, r):
        """log lambda, log Z, V, C and L for every row and draw, nu and where the mean is too large to matter."""
        key = eta.tobytes(), r.tobytes()
        if self.last is None or self.last[0] != key:
            table = TABLES[self.outcome]
            zeta = self.T @ r[:self.s]
            low = table.eta[0]
            far, inner = eta > table.high, np.clip(eta, low, table.high)
            all_ = np.empty((5, *eta.shape))
            for z in np.unique(zeta):
                own = zeta == z
                if not table.range[0] <= z <= table.range[1]:
                    all_[:, own] = np.nan
                    continue
                all_[:, own] = np.moveaxis(table.at(z)(inner[own]), -1, 0)
            small = eta < low  # Poisson with almost no counts; only trial steps get here
            all_[:, small] = np.stack([eta, np.exp(eta), np.exp(eta), 0 * eta, 0 * eta])[:, small]
            self.last = key, (*all_, np.exp(zeta)[:, None], far)
        return self.last[1]

    def counts(self, y, eta, r):
        if self.is_poisson:
            return y * eta - np.exp(eta) - sp.gammaln(y + 1)
        t, Z, _, _, _, nu, far = self.functions(eta, r)
        return np.where(far, -1e4, y * t - Z - nu * sp.gammaln(y + 1))

    def rows(self, eta, r):
        return self.counts(self.y[:, None], eta, r)

    def score(self, eta, r):
        y = self.y[:, None]
        if self.is_poisson:
            return y - np.exp(eta), []
        _, _, V, C, L, nu, far = self.functions(eta, r)
        gap = np.where(far, 0, y - np.exp(np.minimum(eta, TABLES[self.outcome].high)))
        by_zeta = nu * (gap * C / V - np.where(far, 0, sp.gammaln(y + 1) - L))
        return gap * np.exp(eta) / V, [self.T[:, [j]] * by_zeta for j in range(self.s)]

    def bend(self, eta, r):
        """(190) in place of the second derivative."""
        if self.is_poisson:
            return np.exp(eta)
        _, _, V, _, _, nu, _ = self.functions(eta, r)
        return np.minimum(np.exp(2 * eta) / V, np.maximum(1, nu) * np.exp(eta))

    def best(self, columns, random, apart=False):
        return super(inflated.Inflated, self).best(columns, random, apart)

    def dispersion_test(self, folder, case, value, columns, random):
        """Against one dispersion for every row, or against Poisson."""
        if case[4]:
            simpler, df = type(self)(folder, case, []), self.s - 1
        else:
            simpler, df = POISSON[type(self)](folder, case, []), 1
        return 2 * (value - simpler.best(columns, random)[1]), df


class Placed(Placing, Steady):
    def __init__(self, *arguments):
        super().__init__(*arguments)
        self.prepare(inflated.validate_random.DRAWS)


class Plain(Steady):
    """The Poisson model."""
    is_poisson = True

    def __init__(self, *arguments):
        super().__init__(*arguments)
        self.T, self.s, self.q = self.T[:, :0], 0, 0


class PlacedPlain(Placing, Plain):
    def __init__(self, *arguments):
        super().__init__(*arguments)
        self.prepare(inflated.validate_random.DRAWS)


POISSON = {Steady: Plain, Placed: PlacedPlain}


def run(name):
    outcome, *case = CASES[name]
    Steady.outcome = outcome
    TABLES[outcome] = Table(RANGES[outcome])
    return inflated.report(sys.argv[1], name, tuple(case), (Steady, Placed))


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        for lines in pool.map(run, sys.argv[2:] or list(CASES)):
            print("\n".join(lines), flush=True)
