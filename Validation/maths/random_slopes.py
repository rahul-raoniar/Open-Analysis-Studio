"""Symbolic checks of section 3 of Docs/Maths.md: random intercept and slopes. Needs SymPy.

Every line compares a formula in that file with what SymPy gets by differentiating the
definition. The script fails if any difference is not exactly zero.
"""
import sys

import sympy as sp

failures = 0


def check(name, difference):
    global failures
    zero = sp.simplify(sp.expand(sp.sympify(difference).doit())) == 0
    failures += not zero
    print(f"{'ok  ' if zero else 'FAIL'} {name}")


# The index, eq. 43 to 46: three correlated random effects.
l1, l2, l3 = sp.symbols("lambda1:4", real=True)
g21, g31, g32 = sp.symbols("g21 g31 g32", real=True)
z = sp.Matrix(sp.symbols("z1:4", real=True))
v = sp.Matrix(sp.symbols("v1:4", real=True))
G = sp.Matrix([[sp.exp(l1), 0, 0], [g21, sp.exp(l2), 0], [g31, g32, sp.exp(l3)]])
S = G * G.T
c = G.T * z
u = (z.T * G * v)[0]
check("the random part is c'v", u - (c.T * v)[0])
check("its variance is z' Sigma z = c'c", sp.expand((z.T * S * z)[0] - (c.T * c)[0]))
entries = [(0, 0, l1), (1, 0, g21), (1, 1, l2), (2, 0, g31), (2, 1, g32), (2, 2, l3)]


def scale(k, m):
    return G[k, k] if k == m else 1


for k, m, p in entries:
    check(f"index in entry {k + 1}{m + 1}", sp.diff(u, p) - scale(k, m) * z[k] * v[m])
    check(f"index in entry {k + 1}{m + 1}, twice", sp.diff(u, p, 2) - (sp.diff(u, p) if k == m else 0))
    check(f"half the variance in entry {k + 1}{m + 1}", sp.diff((c.T * c)[0] / 2, p) - scale(k, m) * z[k] * c[m])
    for a in range(3):
        formula = scale(k, m) * ((c[m] if a == k else 0) + G[a, m] * z[k])
        check(f"(Sigma z)_{a + 1} in entry {k + 1}{m + 1}", sp.diff((S * z)[a], p) - formula)

# A group's gradient and Hessian, eq. 47 to 49, for unknown row functions of the index and one extra
# parameter. Two rows, two nodes, one variable with a fixed effect, and a correlated intercept and slope.
b, r, e, e2 = sp.symbols("b r e e2", real=True)
x = sp.symbols("x1:3", real=True)
nodes = [sp.symbols("v11 v12", real=True), sp.symbols("v21 v22", real=True)]
weights = sp.symbols("w1:3", positive=True)
parameters = (b, r, l1, g21, l2)
A, B = sp.exp(l1), sp.exp(l2)


def index(i, node):
    return x[i] * b + A * node[0] + x[i] * (g21 * node[0] + B * node[1])


# Row functions with free Taylor coefficients around each point are the most general that second derivatives can see.
def row(i, n, at, extra):
    t = sp.symbols(f"L{i}{n}_:6", real=True)
    d, f = at - sp.Symbol(f"E{i}{n}"), extra - sp.Symbol("R")
    return t[0] + t[1] * d + t[2] * f + t[3] * d**2 / 2 + t[4] * d * f + t[5] * f**2 / 2, t


joint, tables = [], []
for n, node in enumerate(nodes):
    parts = [row(i, n, index(i, node), r) for i in range(2)]
    joint.append(sum(q[0] for q in parts))
    tables.append([q[1] for q in parts])
total = sum(w * sp.exp(j) for w, j in zip(weights, joint))
here = {sp.Symbol(f"E{i}{n}"): index(i, node) for n, node in enumerate(nodes) for i in range(2)} | {sp.Symbol("R"): r}
probability = [w * sp.exp(sum(t[0] for t in tables[n])) for n, w in enumerate(weights)]
probability = [q / sum(probability) for q in probability]
scores, seconds = [], []
for n, node in enumerate(nodes):
    s, h = sp.zeros(5, 1), sp.zeros(5, 5)
    for i in range(2):
        t = tables[n][i]
        w = sp.Matrix([x[i], 0, A * node[0], x[i] * node[0], B * x[i] * node[1]])
        s += t[1] * w + sp.Matrix([0, t[2], 0, 0, 0])
        h += t[3] * w * w.T
        for k in range(5):
            h[k, 1] += t[4] * w[k]
            h[1, k] += t[4] * w[k]
        h[1, 1] += t[5]
        h[2, 2] += t[1] * w[2]
        h[4, 4] += t[1] * w[4]
    scores.append(s)
    seconds.append(h)
mean = sum((q * s for q, s in zip(probability, scores)), sp.zeros(5, 1))
second = sum((q * (h + s * s.T) for q, h, s in zip(probability, seconds, scores)), sp.zeros(5, 5)) - mean * mean.T
names = ("b", "extra", "lambda1", "gamma21", "lambda2")
first = [sp.diff(total, p) for p in parameters]
for k in range(5):
    check(f"group gradient: {names[k]}", (first[k] / total).subs(here, simultaneous=True) - mean[k])
for k in range(5):
    for m in range(k, 5):
        value = sp.diff(first[k], parameters[m]) / total - first[k] * first[m] / total**2
        check(f"group Hessian: {names[k]}, {names[m]}", value.subs(here, simultaneous=True) - second[k, m])

# Standard deviations and correlations, eq. 52 and 53.
sd = [sp.sqrt(S[k, k]) for k in range(3)]
for k, m, p in entries:
    check(f"log of standard deviation {k + 1} in entry {k + 1}{m + 1}", sp.diff(sp.log(sd[k]), p) - scale(k, m) * G[k, m] / S[k, k])
for a, d in ((1, 0), (2, 0), (2, 1)):
    rho = S[a, d] / (sd[a] * sd[d])
    for k, m, p in entries:
        formula = 0
        for own, other in ((a, d), (d, a)):
            if k == own:
                formula += scale(k, m) * (G[other, m] / (sd[own] * sd[other]) - rho * G[own, m] / S[own, own])
        check(f"correlation {a + 1}{d + 1} in entry {k + 1}{m + 1}", sp.diff(rho, p) - formula)
q = sp.symbols("q", real=True)
check("derivative of artanh(rho)", sp.diff(sp.atanh(q), q) - 1 / (1 - q**2))

# Small random effects, eq. 54: with score vector s and curvature matrix H of a group, only their second-order terms matter.
t, s1, s2, h11, h12, h22, a, d, f = sp.symbols("t s1 s2 h11 h12 h22 a d f", real=True)
v1, v2 = sp.symbols("v1 v2", real=True)
g1, g2 = a * v1, d * v1 + f * v2
inside = sp.series(sp.exp(t * (s1 * g1 + s2 * g2) + t**2 * (h11 * g1**2 + 2 * h12 * g1 * g2 + h22 * g2**2) / 2), t, 0, 3).removeO()
moments = sp.Poly(sp.expand(inside), v1, v2)
average = sum(coefficient * (sp.factorial2(i - 1) if i % 2 == 0 else 0) * (sp.factorial2(j - 1) if j % 2 == 0 else 0)
              for (i, j), coefficient in moments.terms())
gain = sp.series(sp.log(average), t, 0, 3).removeO()
small = sp.Matrix([[a, 0], [d, f]]) * sp.Matrix([[a, 0], [d, f]]).T
curve = sp.Matrix([[s1**2 + h11, s1 * s2 + h12], [s1 * s2 + h12, s2**2 + h22]])
check("log-likelihood near Sigma = 0", gain - t**2 * (small * curve).trace() / 2)

# Averages over the groups, eq. 58 to 62.
eta, k3 = sp.symbols("eta k3", real=True)
s = sp.symbols("s", positive=True)
F = 1 / (1 + sp.exp(-eta))
y = sp.diff(F, eta)
check("logistic f''' = f'(1 - 12 f)", sp.diff(y, eta, 3) - sp.diff(y, eta) * (1 - 12 * y))
y = sp.exp(-eta**2 / 2) / sp.sqrt(2 * sp.pi)
check("normal f''' = (3 eta - eta^3) f", sp.diff(y, eta, 3) - (3 * eta - eta**3) * y)
M = sp.exp(eta + s / 2)  # s is the variance here
check("counts: dM/d(variance) = M''/2", sp.diff(M, s) - sp.diff(M, eta, 2) / 2)
bk, xk = sp.symbols("b_k x_k", real=True)
zx = sp.Matrix([1, xk])
S2 = S[:2, :2]
mean = sp.exp(eta + bk * xk + (zx.T * S2 * zx)[0] / 2)
check("counts: effect of a variable with a random slope", sp.diff(mean, xk) / mean - (bk + (S2 * zx)[1]))
more = zx.subs(xk, xk + 1)
check("counts: ratio for one unit more", bk + ((more.T * S2 * more)[0] - (zx.T * S2 * zx)[0]) / 2 - (bk + (S2 * zx)[1] + S2[1, 1] / 2))
variance = (zx.T * S2 * zx)[0]
# A function of the index and the variance that satisfies the heat equation, for the general effect.
wave = sp.exp(k3 * (eta + bk * xk) + k3**2 * variance / 2)
check("any model: effect of a variable with a random slope", sp.diff(wave, xk) - (bk * k3 * wave + (S2 * zx)[1] * k3**2 * wave))

# Moving the zero of a variable, eq. 56.
shift = sp.symbols("shift", real=True)
R = sp.Matrix([[1, shift], [0, 1]])
moved = sp.Matrix([1, xk - shift])
check("a correlated intercept absorbs a new zero", sp.expand((zx.T * S2 * zx)[0] - (moved.T * (R * S2 * R.T) * moved)[0]))
check("its correlation term", sp.expand((R * sp.diag(a, d) * R.T)[0, 1] - shift * d))

print(f"\n{failures} failures")
sys.exit(failures > 0)
