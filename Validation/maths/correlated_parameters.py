"""Symbolic checks of section 6 of Docs/Maths.md: correlated random parameters. Needs SymPy.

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


# Eq. 104 to 106, three coefficients: normal, lognormal and lognormal with a negative sign.
z, w, m = (sp.Matrix(sp.symbols(f"{s}1:4", real=True)) for s in "zwm")
lam = sp.symbols("lambda1:4", real=True)
g = {(k, l): sp.Symbol(f"gamma{k + 1}{l + 1}", real=True) for k in range(3) for l in range(k)}
Gamma = sp.Matrix(3, 3, lambda k, l: sp.exp(lam[k]) if k == l else g.get((k, l), 0))
Sigma = Gamma * Gamma.T
a = m + Gamma * w
kinds, q = ("normal", "lognormal", "lognormal"), (1, 1, -1)
beta = [a[k] if kinds[k] == "normal" else q[k] * sp.exp(a[k]) for k in range(3)]
eta = sum(z[k] * beta[k] for k in range(3))
theta = [(k, None) for k in range(3)] + [(k, l) for k in range(3) for l in range(k + 1)]
symbol = {t: m[t[0]] if t[1] is None else lam[t[0]] if t[0] == t[1] else g[t] for t in theta}


def step(t):
    """The derivative of a_k in one of its parameters."""
    return 1 if t[1] is None else sp.exp(lam[t[0]]) * w[t[0]] if t[0] == t[1] else w[t[1]]


A = [1 if kind == "normal" else beta[k] for k, kind in enumerate(kinds)]
check("(106) first derivatives", [sp.diff(eta, symbol[t]) - z[t[0]] * A[t[0]] * step(t) for t in theta])
second = []
for s, t in itertools.combinations_with_replacement(theta, 2):
    k, own = s[0], s == t and s[0] == s[1]
    formula = 0 if s[0] != t[0] else z[k] * ((beta[k] * step(s) * step(t) if kinds[k] == "lognormal" else 0) + (A[k] * step(s) if own else 0))
    second.append(sp.diff(eta, symbol[s], symbol[t]) - formula)
check("(106) second derivatives, all 45 pairs", second)
plain = {v: 0 for v in g.values()}
check("(106) without the gammas is (87)", [sp.diff(eta, lam[1]).subs(plain) - (sp.exp(lam[1]) * w[1] * z[1] * beta[1]).subs(plain),
                                         sp.diff(eta, lam[1], 2).subs(plain) - ((sp.exp(lam[1]) * w[1] + sp.exp(2 * lam[1]) * w[1] ** 2) * z[1] * beta[1]).subs(plain)])
mean = [sp.integrate(a[1] * sp.exp(-w[0] ** 2 / 2) / sp.sqrt(2 * sp.pi), (w[0], -sp.oo, sp.oo))]
check("(104) the mean of a_2 is m_2", mean[0].subs({w[1]: 0}) - m[1])

# Eq. 107 and 108: correlation of two coefficients, from the moments of a bivariate normal.
sk, sl = sp.symbols("sigma_k sigma_l", positive=True)
rho, mk, ml, u, v = sp.symbols("rho m_k m_l u v", real=True)
qk, ql = sp.symbols("q_k q_l")
signs = {qk**2: 1, ql**2: 1}


def normal_expectation(p, r):
    """E exp(p X + r Y) for X, Y normal with means m, standard deviations sigma and correlation rho."""
    return sp.exp(p * mk + r * ml + (p**2 * sk**2 + 2 * p * r * rho * sk * sl + r**2 * sl**2) / 2)


E = normal_expectation
P, Q = sp.symbols("P Q", real=True)
expX_Y = sp.diff(E(P, 1), P).subs(P, 0)  # E[X exp(Y)]
cov = expX_Y - mk * E(0, 1)
varY = E(0, 2) - E(0, 1) ** 2
nl = rho * sl / sp.sqrt(sp.exp(sl**2) - 1)
check("(107) normal and lognormal", sp.simplify(cov / (sk * E(0, 1))) - rho * sl)
check("(107) variance of a lognormal", varY - E(0, 1) ** 2 * (sp.exp(sl**2) - 1))
covll = E(1, 1) - E(1, 0) * E(0, 1)
check("(107) two lognormals", covll / (E(1, 0) * E(0, 1)) - (sp.exp(rho * sk * sl) - 1))
D = sp.sqrt((sp.exp(sk**2) - 1) * (sp.exp(sl**2) - 1))
ll = (sp.exp(rho * sk * sl) - 1) / D
growth = lambda s: s**2 * sp.exp(s**2) / (sp.exp(s**2) - 1)
check("(108) normal and lognormal", [sp.diff(nl, rho) - sl / sp.sqrt(sp.exp(sl**2) - 1), sl * sp.diff(nl, sl) - nl * (1 - growth(sl))])
check("(108) two lognormals", [sp.diff(ll, rho) - sk * sl * sp.exp(rho * sk * sl) / D,
                               sk * sp.diff(ll, sk) - (rho * sk * sl * sp.exp(rho * sk * sl) / D - ll * growth(sk))])
true("(107) two lognormals with sigma = 1 cannot be more negative than -0.37",
     abs(float(ll.subs({rho: -1, sk: 1, sl: 1})) + 0.36788) < 1e-5)

# Eq. 109: rows of one unit depend on Sigma only through Z Sigma Z'.
Z = sp.Matrix(2, 3, sp.symbols("z11:14 z21:24", real=True))
S = sp.Matrix(3, 3, lambda k, l: sp.Symbol(f"S{min(k, l) + 1}{max(k, l) + 1}", real=True))
entry = sum(S[k, l] * (Z[0, k] * Z[1, l] + (Z[0, l] * Z[1, k] if k != l else 0)) for k in range(3) for l in range(k, 3))
check("(109) entry of Z Sigma Z' by the columns of the notes", (Z * S * Z.T)[0, 1] - entry)


def columns(units, K, has_error=False):
    rows = [[U[i][k] * U[j][l] + (U[i][l] * U[j][k] if k != l else 0) for k in range(K) for l in range(k, K)] + ([int(i == j)] if has_error else [])
            for U in units for i in range(len(U)) for j in range(i, len(U))]
    M = sp.Matrix(rows)
    return M.rank(), M.cols


single = lambda rows: [[r] for r in rows]
def free(result): return result[0] == result[1]
x = [2, -1, 3, 5, 1, -2]
true("(109) single rows, constant and number: identified", free(columns(single([(1, a) for a in x]), 2)))
true("(109) the same with a normal error: not", not free(columns(single([(1, a) for a in x]), 2, True)))
true("(109) single rows, two numbers, normal error: identified", free(columns(single([(a, b) for a, b in zip(x, [1, 4, -2, 3, 7, 1])]), 2, True)))
true("(109) single rows, constant and 0/1 variable: not", not free(columns(single([(1, 0), (1, 1), (1, 1)]), 2)))
true("(109) single rows, two categories of one variable: not", not free(columns(single([(0, 0), (1, 0), (0, 1)]), 2)))
true("(109) panel, constant and 0/1 variable that varies: identified, also with a normal error",
     free(columns([[(1, 0), (1, 1), (1, 1)], [(1, 0), (1, 0), (1, 1)]], 2, True)))
true("(109) panel, constant and 0/1 variable that never varies in a unit: not",
     not free(columns([[(1, 0), (1, 0)], [(1, 1), (1, 1)]], 2)))
true("(109) panel, two categories that meet in one unit: identified", free(columns([[(0, 0), (1, 0), (0, 1)], [(1, 0), (0, 0)]], 2)))
true("(109) panel, two categories that never meet in a unit: not", not free(columns([[(0, 0), (1, 0)], [(0, 1), (0, 0)]], 2)))

# Leaving out coefficient k: exactly nested with the same draws only if it is the last.
drop = {symbol[(2, 0)]: 0, symbol[(2, 1)]: 0}
check("the last coefficient can be taken out exactly", [(Gamma * w).subs(drop)[i] - (Gamma[:2, :2] * w[:2, :])[i] for i in range(2)])
true("a middle one leaves its draws in the later coefficients", (Gamma * w)[2].has(w[1]))

print(f"{failures} failed")
raise SystemExit(failures > 0)
