"""Checks of section 4 of Docs/Maths.md, linear regression with a random intercept and slopes. Needs SymPy.

Everything is computed with exact fractions, at several random points. Each derivative of the log-likelihood is taken
by SymPy and compared with the formula of the notes, so a check passes only if the two are equal, not merely close.
"""
import random
import sys

import sympy as sp

random.seed(4)
count = failures = 0


def check(name, difference):
    global count, failures
    count += 1
    good = sp.Matrix([difference]).applyfunc(sp.cancel).is_zero_matrix
    failures += not good
    print("ok  " if good else "FAIL", name)


def number(low=-6, high=6):
    return sp.Rational(random.randint(low * 5, high * 5), random.randint(3, 9))


def numbers(rows, columns):
    return sp.Matrix(rows, columns, lambda i, j: number())


def orthonormal(n, columns):
    """The first columns of a random reflection, whose entries are fractions."""
    w = sp.Matrix([random.randint(1, 5) for _ in range(n)])
    return (sp.eye(n) - 2 * w * w.T / (w.T * w)[0])[:, :columns]


def structure(d, correlated):
    """Entries of Delta: symbol, row, column. The symbol of a diagonal entry stands for the entry itself, exp(delta)."""
    return [(sp.Symbol(f"d{k}{m}", positive=(k == m)), k, m) for k in range(d) for m in range(k + 1) if correlated or k == m]


def slope(f, p, k, m):
    """Derivative in delta, the logarithm of a diagonal entry or the entry itself."""
    return sp.diff(f, p) * (p if k == m else 1)


for d, correlated, ranks in ((2, True, (2, 1)), (3, True, (3,)), (3, False, (3, 2)), (1, True, (1, 1))):
    label = f"{d} {'correlated' if correlated else 'independent'}" if d > 1 else "1 slope"
    entries = structure(d, correlated)
    b = sp.Matrix(sp.symbols("b0:2"))
    v = sp.Symbol("v", positive=True)  # the residual variance
    Delta = sp.zeros(d, d)
    for p, k, m in entries:
        Delta[k, m] = p
    Psi = Delta * Delta.T
    point = {p: abs(number()) + 1 if k == m else number() for p, k, m in entries} | {b[0]: number(), b[1]: number(), v: abs(number()) + 1}

    # Eq. 69 to 71: rows against the split, for groups of n rows of which Z has rank q.
    groups, direct, W, N = [], 0, sp.zeros(3, 3), 0
    H, logs, square = [], 0, 0
    for q in ranks:
        n = q + 2
        N += n
        Q, R, T = orthonormal(n, q), numbers(q, d), numbers(n, 3)  # T holds X and y
        Z = Q * R
        E = T - Q * Q.T * T
        W += E.T * E
        groups.append((R, (Q.T * T)[:, :2], (Q.T * T)[:, 2]))
        B = sp.eye(q) + R * Psi * R.T
        full = sp.eye(n) + Z * Psi * Z.T
        r = T[:, 2] - T[:, :2] * b
        a = {**point}
        direct += (r.T * full.subs(a).inv() * r)[0].subs(a)
        e = Q.T * r
        square += ((r - Q * e).T * (r - Q * e))[0] + (e.T * B.adjugate() * e)[0] / B.det()
        logs += sp.log(B.det())
        check(f"{label}: determinant, rank {q} of {n} rows", full.subs(a).det() - B.det().subs(a))
        G = R.T * B.inv() * R
        check(f"{label}: Z'V^-1 Z, rank {q}", (Z.T * full.subs(a).inv() * Z) - G.subs(a))
    check(f"{label}: sum of squares", direct - square.subs(point))

    # Eq. 72 to 75.
    P = {p: point[p] for p, _, _ in entries}
    c = sp.Matrix([-point[b[0]], -point[b[1]], 1])
    s2 = point[v]
    delta = Delta.subs(P)
    psi = delta * delta.T
    first, second = [], {}
    for p, k, m in entries:
        D = sp.zeros(d, d)
        D[k, m] = P[p] if k == m else 1
        first.append((D, k == m))
    Pa = [D * delta.T + delta * D.T for D, _ in first]
    size = len(entries)
    for i in range(size):
        for j in range(size):
            value = first[i][0] * first[j][0].T + first[j][0] * first[i][0].T
            second[i, j] = value + (Pa[i] if i == j and first[i][1] else sp.zeros(d, d))
    gb, gd, hbb, hbd, hdd = (W[:2, :] * c) / s2, [0] * size, -W[:2, :2] / s2, sp.zeros(2, size), sp.zeros(size, size)
    total = (c.T * W * c)[0]
    quadratic = [0] * size
    for R, F, y in groups:
        Bi = (sp.eye(R.rows) + R * psi * R.T).inv()
        e = y - F * sp.Matrix([point[b[0]], point[b[1]]])
        u, S = R.T * Bi * e, R.T * Bi * R
        total += (e.T * Bi * e)[0]
        gb += F.T * Bi * e / s2
        hbb -= F.T * Bi * F / s2
        for i in range(size):
            ui = (u.T * Pa[i] * u)[0]
            quadratic[i] += ui
            gd[i] += (ui / s2 - (S * Pa[i]).trace()) / 2
            hbd[:, i] -= F.T * Bi * R * Pa[i] * u / s2
            for j in range(size):
                hdd[i, j] += ((S * Pa[i] * S * Pa[j]).trace() - (S * second[i, j]).trace()) / 2 \
                    + ((u.T * second[i, j] * u)[0] / 2 - (u.T * Pa[i] * S * Pa[j] * u)[0]) / s2
    # log L without its constant. The logarithms are gone after the first derivative.
    L = -(N * sp.log(v) + logs + square / v) / 2
    db = [sp.diff(L, x) for x in b]
    dl = 2 * v * sp.diff(L, v)
    dd = [slope(L, *entry) for entry in entries]
    check(f"{label}: gradient, coefficients", sp.Matrix(db).subs(point) - gb)
    check(f"{label}: gradient, log residual deviation", dl.subs(point) - (total / s2 - N))
    check(f"{label}: gradient, entries of Delta", sp.Matrix(dd).subs(point) - sp.Matrix(gd))
    check(f"{label}: Hessian, coefficients", sp.Matrix(2, 2, lambda i, j: sp.diff(db[i], b[j])).subs(point) - hbb)
    check(f"{label}: Hessian, coefficients and log residual deviation", sp.Matrix([2 * v * sp.diff(x, v) for x in db]).subs(point) + 2 * gb)
    check(f"{label}: Hessian, log residual deviation twice", (2 * v * sp.diff(dl, v)).subs(point) + 2 * total / s2)
    check(f"{label}: Hessian, entries and log residual deviation",
          sp.Matrix([2 * v * sp.diff(x, v) for x in dd]).subs(point) + sp.Matrix(quadratic) / s2)
    check(f"{label}: Hessian, coefficients and entries",
          sp.Matrix(2, size, lambda i, j: slope(db[i], *entries[j])).subs(point) - hbd)
    for i in range(size):
        for j in range(i, size):
            check(f"{label}: Hessian, entries {i + 1} and {j + 1}", slope(dd[i], *entries[j]).subs(point) - hdd[i, j])

# One random intercept gives the split into sums within and between groups of the model already in the app.
n, t, v, mean = sp.symbols("n t v mean", positive=True)
R, e = sp.sqrt(n), sp.sqrt(n) * mean
B = 1 + R * t / v * R
check("random intercept: determinant", v * B - (v + n * t))
check("random intercept: squares between groups", e**2 / B / v - n * mean**2 / (v + n * t))

# Eq. 78: from the entries of Delta to those of Gamma = sigma_e Delta.
le, x, g = sp.symbols("le x g", real=True)
check("log of a diagonal entry of Gamma", sp.simplify(sp.expand_log(sp.log(sp.exp(le) * sp.exp(x)), force=True) - (x + le)))
check("other entry of Gamma, in log sigma_e", sp.diff(sp.exp(le) * g, le) - sp.exp(le) * g)

print(f"{count - failures} ok, {failures} failed")
sys.exit(failures > 0)
