"""Symbolic checks of section 7 of Docs/Maths.md: multinomial logit with random parameters. Needs SymPy.

Each line compares a formula of the notes with the same quantity worked out from its definition.
The script fails if any of them differs.
"""
import itertools

import sympy as sp

failures = 0


def check(name, difference):
    global failures
    passed = all(sp.simplify(d) == 0 for d in (difference if isinstance(difference, (list, tuple, sp.MatrixBase)) else [difference]))
    failures += not passed
    print("ok  " if passed else "FAIL", name)


def true(name, passed):
    check(name, 0 if passed else 1)


# Eq. 111, 112 and 117, four categories.
C = 4
e = (sp.Integer(0),) + sp.symbols("eta1:4", real=True)
total = sum(sp.exp(v) for v in e)
p = [sp.exp(v) / total for v in e]
row = lambda y: e[y] - sp.log(total)
one = lambda c, m: 1 if c == m else 0
check("(112) first derivatives", [sp.diff(row(y), e[c]) - (one(y, c) - p[c]) for y in range(C) for c in range(1, C)])
check("(112) second derivatives", [sp.diff(row(y), e[c], e[m]) + p[c] * (one(c, m) - p[m]) for y in range(C) for c in range(1, C) for m in range(1, C)])
binary = {e[2]: -sp.oo, e[3]: -sp.oo}
check("(111) two categories are the binary logit", [p[1].subs(binary) - 1 / (1 + sp.exp(-e[1])), row(1).subs(binary) + sp.log(1 + sp.exp(-e[1]))])
check("(117) P(m) = P(m | not c) P(not c)", [p[m] - sp.exp(e[m]) / (total - sp.exp(e[1])) * (1 - p[1]) for m in (0, 2, 3)])
check("(117) P(c) is a binary logit", p[1] - 1 / (1 + sp.exp(-(e[1] - sp.log(total - sp.exp(e[1]))))))

# Eq. 110, 113 and 118 to 120: three categories, constant and one variable. The coefficients of the variable are random, normal for category 1
# and lognormal below zero for category 2, and correlated. Two rows, two draws.
b = sp.symbols("b10 b20", real=True)
m1, m2, l1, g, l2 = sp.symbols("m1 m2 lambda1 gamma lambda2", real=True)
theta = [b[0], b[1], m1, m2, l1, g, l2]
xs, ws = sp.symbols("x1:3", real=True), [sp.symbols(f"w{r}_1:3", real=True) for r in (1, 2)]


def coefficients(w):
    return m1 + sp.exp(l1) * w[0], -sp.exp(m2 + g * w[0] + sp.exp(l2) * w[1])


def omega(x, w):
    """First derivatives of the two indices, written out from (106)."""
    beta = coefficients(w)[1]
    return (sp.Matrix([1, 0, x, 0, x * sp.exp(l1) * w[0], 0, 0]),
            sp.Matrix([0, 1, 0, x * beta, 0, x * beta * w[0], x * beta * sp.exp(l2) * w[1]]))


def bend(x, w):
    """Second derivatives of the two indices, from (106)."""
    beta = coefficients(w)[1]
    one_, two = sp.zeros(7, 7), sp.zeros(7, 7)
    one_[4, 4] = x * sp.exp(l1) * w[0]
    d = {3: 1, 5: w[0], 6: sp.exp(l2) * w[1]}
    for s, t in itertools.product(d, d):
        two[s, t] = x * beta * (d[s] * d[t] + (d[6] if s == t == 6 else 0))
    return one_, two


def indices(x, w):
    beta = coefficients(w)
    return b[0] + x * beta[0], b[1] + x * beta[1]


def shares(x, w):
    u = (sp.Integer(0), *indices(x, w))
    t = sum(sp.exp(v) for v in u)
    return [sp.exp(v) / t for v in u]


x, w = xs[0], ws[0]
check("(110) derivatives of the indices", [sp.diff(indices(x, w)[c], t) - omega(x, w)[c][i] for c in range(2) for i, t in enumerate(theta)])
check("(110) their second derivatives", [sp.diff(indices(x, w)[c], s, t) - bend(x, w)[c][i, j] for c in range(2) for i, s in enumerate(theta) for j, t in enumerate(theta)])

place = dict(zip([*theta, *xs, *ws[0], *ws[1]], map(sp.Rational, "1/3 -1/2 2/5 -1/4 -2/3 3/7 -1/2 3/2 -4/5 1/2 -2/3 -3/4 5/4".split())))
number = lambda f: sp.N(f.subs(place), 30)
close = lambda pairs: max(abs(number(u) - number(v)) for u, v in pairs) < 1e-20
ys = (2, 1)


def parts(w):
    logs, s, h = 0, sp.zeros(7, 1), sp.zeros(7, 7)
    for x, y in zip(xs, ys):
        P, O, B = shares(x, w), omega(x, w), bend(x, w)
        logs += sp.log(P[y])
        middle = P[1] * O[0] + P[2] * O[1]
        s += O[y - 1] - middle
        h += middle * middle.T
        for c in (1, 2):
            h += (one(y, c) - P[c]) * B[c - 1] - P[c] * O[c - 1] * O[c - 1].T
    return logs, s, h


draws = [parts(w) for w in ws]
whole = sum(sp.exp(a) for a, _, _ in draws)
mean = sum((sp.exp(a) / whole * s for a, s, _ in draws), sp.zeros(7, 1))
full = sum((sp.exp(a) / whole * (h + s * s.T) for a, s, h in draws), sp.zeros(7, 7)) - mean * mean.T
target = sp.log(whole / 2)
true("(113) with (89), gradient of a unit", close([(sp.diff(target, t), mean[i]) for i, t in enumerate(theta)]))
true("(113) with (89), Hessian of a unit, all 28 entries",
     close([(sp.diff(target, theta[i], theta[j]), full[i, j]) for i in range(7) for j in range(i, 7)]))

P, O, beta = shares(x, w), omega(x, w), (sp.Integer(0), *coefficients(w))
O = (sp.zeros(7, 1), *O)
middle = P[1] * O[1] + P[2] * O[2]
true("(118) derivatives of a probability", close([(sp.diff(P[c], t), P[c] * (O[c][i] - middle[i])) for c in range(3) for i, t in enumerate(theta)]))
average = sum(P[c] * beta[c] for c in range(3))
effect = [P[c] * (beta[c] - average) for c in range(3)]
true("(119) effect of the variable", close([(sp.diff(P[c], x), effect[c]) for c in range(3)]))
true("(119) the effects add up to 0", close([(sum(effect), sp.Integer(0))]))
pairs = []
for i, t in enumerate(theta):
    dbeta = [sp.diff(v, t) for v in beta]
    dP = [P[c] * (O[c][i] - middle[i]) for c in range(3)]
    for c in range(3):
        pairs.append((sp.diff(effect[c], t), dP[c] * (beta[c] - average) + P[c] * (dbeta[c] - sum(P[m] * dbeta[m] + beta[m] * dP[m] for m in range(3)))))
true("(120) derivatives of the effect", close(pairs))

# Eq. 114: another base category.
new = [v - e[2] for v in e]
other = sum(sp.exp(v) for v in new)
check("(114) subtracting one index from all leaves the probabilities", [sp.exp(new[c]) / other - p[c] for c in range(C)])
S = sp.Matrix(2, 2, lambda i, j: sp.Symbol(f"S{min(i, j) + 1}{max(i, j) + 1}", real=True))
D = sp.Matrix([[0, -1], [1, -1]])  # Categories 0 and 1 against 2, in place of 1 and 2 against 0.
moved = D * S * D.T
check("(114) covariance with the new base, three categories",
      [moved[0, 0] - S[1, 1], moved[1, 1] - (S[0, 0] - 2 * S[0, 1] + S[1, 1]), moved[0, 1] - (S[1, 1] - S[0, 1])])
true("(114) independent coefficients become correlated", moved.subs(S[0, 1], 0)[0, 1] != 0)
true("(114) the determinant of the change of base is 1 or -1", all(
    abs(sp.Matrix(C_ - 1, C_ - 1, lambda i, j: -1 if j == C_ - 2 else one(i - 1, j)).det()) == 1 for C_ in range(2, 7)))


# Eq. 115: what the covariances can be told from.
def identified(units, places, K, correlated=True):
    """`units` holds the z of every row, `places` the category of every coefficient. One line for every pair (row, category)."""
    lines, categories = [], sorted(set(places))
    for U in units:
        spots = [(z, c) for z in U for c in categories]
        for a, (z, c) in enumerate(spots):
            for v, m in spots[a:]:
                term = lambda k, l: z[k] * v[l] * one(places[k], c) * one(places[l], m)
                lines.append([term(k, l) + (term(l, k) if k != l else 0) for k in range(K) for l in range(k, K) if correlated or k == l])
    M = sp.Matrix(lines)
    return M.rank() == M.cols


Z = sp.Matrix(2, 3, sp.symbols("z11:14 z21:24", real=True))
G = sp.Matrix(3, 3, lambda k, l: sp.Symbol(f"G{min(k, l) + 1}{max(k, l) + 1}", real=True))
where = (1, 1, 2)
index = lambda i, c: sp.Matrix([Z[i, k] * one(where[k], c) for k in range(3)])
for c, m in ((1, 1), (1, 2), (2, 2)):
    lhs = (index(0, c).T * G * index(1, m))[0]
    rhs = sum(G[k, l] * (Z[0, k] * Z[1, l] * one(where[k], c) * one(where[l], m)
                         + (Z[0, l] * Z[1, k] * one(where[l], c) * one(where[k], m) if k != l else 0)) for k in range(3) for l in range(k, 3))
    check(f"(115) covariance of index {c} of one row and index {m} of another", lhs - rhs)

numbers, single = (2, -1, 3, 5, 1, -2), lambda rows: [[r] for r in rows]
true("(115) single rows, constants of two categories: not ruled out", identified(single([(1, 1)] * 3), (1, 2), 2))
true("(115) single rows, one 0/1 variable, two categories: not ruled out", identified(single([(0, 0), (1, 1)]), (1, 2), 2))
true("(115) single rows, constant and number, same category: not ruled out", identified(single([(1, a) for a in numbers]), (1, 1), 2))
true("(115) single rows, constant and 0/1 variable, same category: ruled out", not identified(single([(1, 0), (1, 1)]), (1, 1), 2))
true("(115) single rows, constant and 0/1 variable, different categories: not ruled out", identified(single([(1, 0), (1, 1)]), (1, 2), 2))
true("(115) single rows, constant and 0/1 variable for both categories: ruled out", not identified(single([(1, 0, 1, 0), (1, 1, 1, 1)]), (1, 1, 2, 2), 4))
true("(115) panel, the same, varying within a unit: not ruled out", identified([[(1, 0, 1, 0), (1, 1, 1, 1)]], (1, 1, 2, 2), 4))
true("(115) single rows, two categories of a variable, same outcome: ruled out", not identified(single([(0, 0), (1, 0), (0, 1)]), (1, 1), 2))
true("(115) single rows, two categories of a variable, different outcomes: ruled out", not identified(single([(0, 0), (1, 0), (0, 1)]), (1, 2), 2))

# The number of variances and covariances of C - 1 constants, against the C(C - 1)/2 - 1 that a probit could tell.
true("correlated constants have one parameter more than Walker et al.'s order condition allows",
     all((c - 1) * c // 2 == (c * (c - 1) // 2 - 1) + 1 for c in range(2, 9)) and [c * (c - 1) // 2 - 1 for c in (2, 3, 4, 5)] == [0, 2, 5, 9])

print(f"{failures} failed")
raise SystemExit(failures > 0)
