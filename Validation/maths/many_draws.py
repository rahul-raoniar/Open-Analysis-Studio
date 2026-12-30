"""Which draws suit more than five random coefficients: Halton, scrambled Halton or scrambled Sobol. Needs NumPy and SciPy.

Every number comes from whole-number arithmetic below 2^53, so that R, Python and Swift can build exactly the same draws.
  python3 many_draws.py check      the generators against SciPy and against their defining properties
  python3 many_draws.py errors     the error of the simulated log-likelihood at the true parameters; numbers after it choose how many random coefficients
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
from scipy.special import expit, log_expit, logsumexp, ndtri
from scipy.stats import qmc

PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47)
BITS = 30
# Joe & Kuo (2008), new-joe-kuo-6.21201, dimensions 2 to 15: degree, coefficients of the polynomial, first direction numbers.
JOE_KUO = ((1, 0, (1,)), (2, 1, (1, 3)), (3, 1, (1, 3, 1)), (3, 2, (1, 1, 1)), (4, 1, (1, 1, 3, 3)), (4, 4, (1, 3, 5, 13)),
           (5, 2, (1, 1, 5, 5, 17)), (5, 4, (1, 1, 5, 5, 5)), (5, 7, (1, 1, 7, 11, 19)), (5, 11, (1, 1, 5, 1, 1)), (5, 13, (1, 1, 1, 3, 11)),
           (5, 14, (1, 3, 5, 5, 31)), (6, 1, (1, 3, 3, 9, 7, 49)), (6, 13, (1, 1, 1, 15, 21, 21)))


class Lehmer:
    """Park & Miller (1988): x <- 16807 x mod (2^31 - 1). Only used to choose the scrambling."""

    def __init__(self, seed):
        self.x = seed
        for _ in range(10):
            self.next()

    def next(self):
        self.x = 16807 * self.x % 2147483647
        return self.x

    def below(self, n):
        return self.next() * n // 2147483647


def seed_of(seed, dimension):
    return 1000003 * seed + 7919 * (dimension + 1)


def halton(t, dimension, seed=None):
    return radical(t + 100, PRIMES[dimension], None)


def radical(t, p, tables):
    value, place, k = np.zeros(len(t)), 1 / p, 0
    t = t.copy()
    while (t.any() if tables is None else k < len(tables)):
        digit = t % p
        value += place * (digit if tables is None else tables[k][digit])
        t //= p
        place /= p
        k += 1
    return value


@lru_cache(None)
def permutations(dimension, seed):
    """One random permutation of the digits for every place, as in Owen (2017), until a place is worth less than 2^-40."""
    p, g, tables = PRIMES[dimension], Lehmer(seed_of(seed, dimension)), []
    while p ** len(tables) < 2**40:
        a = list(range(p))
        for i in range(p - 1, 0, -1):
            j = g.below(i + 1)
            a[i], a[j] = a[j], a[i]
        tables.append(np.array(a))
    return tables


def scrambled_halton(t, dimension, seed):
    tables = permutations(dimension, seed)
    # The middle of the last cell, so that 0 and 1 never occur.
    return radical(t, PRIMES[dimension], tables) + 0.5 * PRIMES[dimension] ** -float(len(tables))


def directions(dimension):
    if dimension == 0:
        return [1 << (BITS - 1 - i) for i in range(BITS)]
    s, a, m = JOE_KUO[dimension - 1]
    v = [m[i] << (BITS - 1 - i) for i in range(s)]
    for i in range(s, BITS):
        new = v[i - s] ^ (v[i - s] >> s)
        for k in range(1, s):
            if a >> (s - 1 - k) & 1:
                new ^= v[i - k]
        v.append(new)
    return v


@lru_cache(None)
def scrambled_directions(dimension, seed):
    """A random lower triangular binary matrix with ones on the diagonal (Matousek 1998) and a random shift of all digits."""
    g = Lehmer(seed_of(seed, dimension))
    rows = [sum(g.below(2) << (BITS - 1 - c) for c in range(r)) | 1 << (BITS - 1 - r) for r in range(BITS)]
    shift = sum(g.below(2) << b for b in range(BITS))
    return [sum((bin(row & v).count("1") & 1) << (BITS - 1 - r) for r, row in enumerate(rows)) for v in directions(dimension)], shift


def sobol(t, dimension, seed=None):
    v, x = (directions(dimension), 0) if seed is None else scrambled_directions(dimension, seed)
    x = np.full(len(t), x, dtype=np.int64)
    for i in range(BITS):
        if not (t >> i).any():
            break
        x ^= np.where(t >> i & 1, v[i], 0)
    return (x + (0 if seed is None else 0.5)) / 2**BITS


def pseudo(t, dimension, seed):
    # Only a baseline: every block of units gets its own stream.
    return np.random.default_rng([seed, dimension, int(t[0])]).uniform(size=len(t))


KINDS = {"halton": halton, "scrambled": scrambled_halton, "sobol": sobol, "pseudo": pseudo}


def uniforms(kind, units, R, K, first=0, seed=1):
    """Units first ... first + units - 1. Each has its own part of one long sequence."""
    t = np.arange(first * R, (first + units) * R) + (1 if kind == "halton" else 0)
    return np.stack([KINDS[kind](t, k, seed) for k in range(K)], axis=1).reshape(units, R, K)


def check():
    ok = lambda name, passed: print("ok  " if passed else "FAIL", name, flush=True)
    t = np.arange(4096)
    # SciPy takes the points in the order of the Gray code.
    ok("Sobol numbers without scrambling are those of SciPy in 15 dimensions",
       np.array_equal(np.stack([sobol(t ^ t >> 1, d) for d in range(15)], 1), qmc.Sobol(15, scramble=False, bits=BITS).random(4096)))
    ok("Halton numbers are those of SciPy", np.allclose(np.stack([halton(t - 100, d) for d in range(15)], 1), qmc.Halton(15, scramble=False).random(4096), atol=1e-14))
    for seed in range(1, 6):
        S, H = (np.stack([f(t, d, seed) for d in range(15)], 1) for f in (sobol, scrambled_halton))
        cells = all(len(set((S[b:b + 512, d] * 512).astype(int))) == 512 for b in range(0, 4096, 512) for d in range(15))
        ok(f"seed {seed}: every block of 512 scrambled Sobol numbers has one in each of 512 equal cells", cells)
        ok(f"seed {seed}: the first p^k scrambled Halton numbers have one in each of p^k equal cells",
           all(len(set((scrambled_halton(np.arange(p**2), d, seed) * p**2).astype(int))) == p**2 for d, p in enumerate(PRIMES)))
        ok(f"seed {seed}: all numbers lie strictly between 0 and 1", 0 < min(S.min(), H.min()) and max(S.max(), H.max()) < 1)
        # A (t, m, 2)-net keeps its quality under scrambling: the same counts in every binary box as without it.
        box = lambda X: sorted(np.unique((X[:256, 3] * 16).astype(int) * 16 + (X[:256, 4] * 16).astype(int), return_counts=True)[1])
        ok(f"seed {seed}: scrambling keeps the net in dimensions 4 and 5", box(S) == box(np.stack([sobol(t, d) for d in range(15)], 1)))
    for K in (5, 8, 10, 15):
        worst = {k: max(abs(np.corrcoef(ndtri(uniforms(k, 1, 512, K)[0]).T)[np.triu_indices(K, 1)])) for k in KINDS}
        print(f"    {K:2d} coefficients, first unit, 512 draws: largest correlation between two sets of draws", {k: round(float(v), 3) for k, v in worst.items()})


DRAWS = ((500, 512), (1000, 1024), (2000, 2048), (5000, 4096))
PLANS = [(k, i) for k in ("pseudo", "halton", "scrambled", "sobol") for i in (0, 1)]


def error(job):
    """Error of log L for one simulated logit data set: by kind of draw, number of draws, and that number or a power of two."""
    rows, K, rho, data_set = job
    rng, units = np.random.default_rng([rows, K, int(10 * rho), data_set]), 200 if rows > 1 else 1000
    # The random terms together have the same spread whatever their number, as in data where each explains a part.
    sd = 1.6 / np.sqrt(K)
    L = np.linalg.cholesky(sd**2 * ((1 - rho) * np.eye(K) + rho))
    z, fixed = rng.normal(size=(units, rows, K)), 0.7 * rng.normal(size=(units, rows))
    z[:, :, 0] = 1
    sign = np.where(rng.uniform(size=fixed.shape) < expit(fixed + np.einsum("utk,uk->ut", z, rng.normal(size=(units, K)) @ L.T)), 1.0, -1.0)
    load = z @ L

    def simulated(kind, R, seed=1):
        total, block = 0.0, max(1, 40000 // R)
        for first in range(0, units, block):
            u = slice(first, min(units, first + block))
            w = ndtri(uniforms(kind, len(load[u]), R, K, first, seed))
            eta = fixed[u][:, :, None] + load[u] @ w.transpose(0, 2, 1)
            total += (logsumexp(log_expit(sign[u][:, :, None] * eta).sum(1), axis=1) - np.log(R)).sum()
        return total

    if rows == 1:
        v, weight = np.polynomial.hermite_e.hermegauss(120)
        exact, doubt = np.log(expit(sign * (fixed + np.sqrt((load[:, 0] ** 2).sum(1))[:, None] * v)) @ (weight / weight.sum())).sum(), 0.0
    else:
        a, b = (simulated("sobol", 2**16, seed) for seed in (101, 102))
        exact, doubt = (a + b) / 2, abs(a - b) / 2
    seeds = {"halton": (1,)}
    return np.array([[np.sqrt(np.mean([(simulated(kind, R[i], s) - exact) ** 2 for s in seeds.get(kind, (1, 2, 3))])) for R in DRAWS] for kind, i in PLANS]), doubt


def errors(pool, sizes, sets=6):
    jobs = [(rows, K, rho, d) for rows in (1, 10) for K in sizes for rho in (0.0, 0.4) for d in range(sets)]
    results = list(pool.map(error, jobs))
    print(f"Root mean square error of log L over {sets} data sets (three scramblings each), at", DRAWS, "draws")
    for start in range(0, len(jobs), sets):
        rows, K, rho, _ = jobs[start]
        e = np.sqrt(np.mean([r[0] ** 2 for r in results[start:start + sets]], axis=0))
        print(f"{'200 units, 10 rows' if rows > 1 else '1000 single rows'}, {K} coefficients, correlation {rho}; reference uncertain by {max(r[1] for r in results[start:start + sets]):.3f}")
        for (kind, i), line in zip(PLANS, e):
            print(f"    {kind:10s} {'powers of 2' if i else 'round      '}", *(f"{x:7.3f}" for x in line), flush=True)


if __name__ == "__main__":
    if "check" in sys.argv:
        check()
    if "errors" in sys.argv:
        with ProcessPoolExecutor(2) as pool:
            errors(pool, [int(a) for a in sys.argv[2:]] or (5, 8, 10, 15))
