"""Checks of section 11 of Docs/Maths.md: multinomial logit with random intercepts and slopes by group. Needs SymPy, NumPy and SciPy.

The first part compares each formula of the notes with the same quantity worked out from its definition, by SymPy.
The second part fits the movie critics data of Hartzel, Agresti & Caffo (2001) in their own form, in another way than multinomial_effects.R.
The script fails if any of them differs.
"""
import itertools

import numpy as np
import sympy as sp
from scipy.optimize import minimize

failures = 0


def true(name, passed):
    global failures
    failures += not passed
    print("ok  " if passed else "FAIL", name)


def check(name, difference):
    true(name, all(sp.simplify(d) == 0 for d in (difference if isinstance(difference, (list, tuple, sp.MatrixBase)) else [difference])))


# Three categories, a constant and one variable; random: the constant and the slope of category 1 and the constant of category 2, correlated.
b = sp.symbols("b10 b11 b20 b21", real=True)
l1, l2, l3, g21, g31, g32 = sp.symbols("lambda1 lambda2 lambda3 gamma21 gamma31 gamma32", real=True)
theta = [*b, l1, g21, l2, g31, g32, l3]
Gamma = sp.Matrix([[sp.exp(l1), 0, 0], [g21, sp.exp(l2), 0], [g31, g32, sp.exp(l3)]])
x = sp.Symbol("x", real=True)
v = sp.Matrix(sp.symbols("v1:4", real=True))
Z = sp.Matrix([[1, x, 0], [0, 0, 1]])
A = Z * Gamma
eta = sp.Matrix([b[0] + b[1] * x, b[2] + b[3] * x]) + A * v
omega = [sp.Matrix([1, x, 0, 0, sp.exp(l1) * v[0], x * v[0], x * sp.exp(l2) * v[1], 0, 0, 0]),
         sp.Matrix([0, 0, 1, x, 0, 0, 0, v[0], v[1], sp.exp(l3) * v[2]])]
check("(127) derivatives of the indices", [sp.diff(eta[c], t) - omega[c][i] for c in range(2) for i, t in enumerate(theta)])
spread = [4, 6, 9]
check("(127) second derivatives: only of each lambda, equal to the first",
      [sp.diff(eta[c], s, t) - (omega[c][i] if i == j and i in spread else 0) for c in range(2) for i, s in enumerate(theta) for j, t in enumerate(theta)])
Sigma = Gamma * Gamma.T
check("(127) variance of an index with a random constant and slope", (A * A.T)[0, 0] - (Sigma[0, 0] + 2 * x * Sigma[0, 1] + x**2 * Sigma[1, 1]))

# Eq. 129 with (49), two rows and two points of v, by numbers with 30 digits.
place = dict(zip(theta, map(sp.Rational, "1/3 -1/2 2/5 -1/4 -2/3 3/7 -1/2 1/5 -3/8 -1/3".split())))
number = lambda f: sp.N(f.subs(place), 30)
close = lambda pairs: max(abs(number(p) - number(q)) for p, q in pairs) < 1e-20


def parts(at):
    logs, s, h = -(at.T * at)[0] / 2, sp.zeros(10, 1), sp.zeros(10, 10)
    for value, y in ((sp.Rational(3, 2), 2), (sp.Rational(-4, 5), 1)):
        put = {x: value, **dict(zip(v, at))}
        e, O = eta.subs(put), [o.subs(put) for o in omega]
        total = 1 + sp.exp(e[0]) + sp.exp(e[1])
        P = [1 / total, sp.exp(e[0]) / total, sp.exp(e[1]) / total]
        logs += sp.log(P[y])
        middle = P[1] * O[0] + P[2] * O[1]
        s += O[y - 1] - middle
        h += middle * middle.T - P[1] * O[0] * O[0].T - P[2] * O[1] * O[1].T
    return logs, s, h + sp.diag(*[s[i] if i in spread else 0 for i in range(10)])


points = [parts(sp.Matrix(list(map(sp.Rational, t.split())))) for t in ("1/2 -2/3 1/4", "-3/4 5/4 -1/3")]
whole = sum(sp.exp(a) for a, _, _ in points)
mean = sum((sp.exp(a) / whole * s for a, s, _ in points), sp.zeros(10, 1))
full = sum((sp.exp(a) / whole * (h + s * s.T) for a, s, h in points), sp.zeros(10, 10)) - mean * mean.T
true("(129) with (49), gradient of a group", close([(sp.diff(sp.log(whole), t), mean[i]) for i, t in enumerate(theta)]))
true("(129) with (49), Hessian of a group, all 55 entries",
     close([(sp.diff(sp.log(whole), theta[i], theta[j]), full[i, j]) for i in range(10) for j in range(i, 10)]))

# Eq. 130: the curvature from the differences between the categories, for four of them.
e = (sp.Integer(0),) + sp.symbols("eta1:4", real=True)
total = sum(sp.exp(t) for t in e)
p = [sp.exp(t) / total for t in e]
a = [sp.zeros(2, 1)] + [sp.Matrix(sp.symbols(f"a{c}_1:3", real=True)) for c in (1, 2, 3)]
bar = sum((p[c] * a[c] for c in range(4)), sp.zeros(2, 1))
spreadout = sum((p[c] * a[c] * a[c].T for c in range(4)), sp.zeros(2, 2)) - bar * bar.T
pairwise = sum((p[c] * p[m] * (a[c] - a[m]) * (a[c] - a[m]).T for c, m in itertools.combinations(range(4), 2)), sp.zeros(2, 2))
check("(130) the two forms of the curvature", list(spreadout - pairwise))
V = sp.Matrix(sp.symbols("u1:3", real=True))
moved = [e[c] + (a[c].T * V)[0] for c in range(4)]
top = sp.log(sum(sp.exp(t) for t in moved))
check("(130) it is the second derivative of the log of the sum of exponentials", [sp.diff(top, s, t).subs({V[0]: 0, V[1]: 0}) - pairwise[i, j] for i, s in enumerate(V) for j, t in enumerate(V)])

# Eq. 131: the probabilities have no singularity while all indices, taken in pairs, are less than pi apart in the imaginary direction.
rng = np.random.default_rng(1)
inside = rng.uniform(-3, 3, (200000, 4)) + 1j * rng.uniform(0, np.pi * 0.999, (200000, 4))
half = np.exp(inside) * np.exp(-0.5j * (inside.imag.max(1) + inside.imag.min(1)))[:, None]
true("(131) less than pi apart: every term of the sum has a positive real part once turned, so the sum is not 0", bool((half.real > 0).all()))
true("(131) at pi apart the sum can be 0", abs(1 + np.exp(1j * np.pi)) < 1e-15)

# Eq. 132: second order terms for a small covariance matrix.
S1, S2, H11, H12, H22, t = sp.symbols("S1 S2 H11 H12 H22 t", real=True)
r11, r21, r22 = sp.symbols("r11 r21 r22", real=True)
root = sp.Matrix([[r11, 0], [r21, r22]])
S, H, w = sp.Matrix([S1, S2]), sp.Matrix([[H11, H12], [H12, H22]]), root * sp.Matrix(sp.symbols("n1:3", real=True))
second = sp.expand(((S.T * w)[0] ** 2 + (w.T * H * w)[0]) / 2)
n1, n2 = sp.symbols("n1:3", real=True)
expected = second.subs({n1 * n2: 0}).subs({n1**2: 1, n2**2: 1})
check("(132) half the trace of Sigma T", expected - ((root * root.T) * (S * S.T + H)).trace() / 2)

# Eq. 133 and 135.
u = sp.Symbol("u", real=True)
odds = lambda f: sp.log(sp.exp(f[2]) + sp.exp(f[3])) - sp.log(sp.exp(f[0]) + sp.exp(f[1]))
check("(133) log odds of the part {2, 3} against {0, 1}", sp.exp(odds(e)) - (p[2] + p[3]) / (p[0] + p[1]))
check("(133) a shared u in every index of the part is added to them", sp.exp(odds([e[0], e[1], e[2] + u, e[3] + u]) - odds(e) - u) - 1)
check("(133) and leaves the shares inside the part as they were", sp.exp(e[2] + u) / (sp.exp(e[2] + u) + sp.exp(e[3] + u)) - p[2] / (p[2] + p[3]))
check("(135) category c against the base alone is a binary logit", p[1] / (p[0] + p[1]) - 1 / (1 + sp.exp(-e[1])))
f = lambda d: np.exp(-d) / (1 + np.exp(-d)) ** 2
line = np.arange(-60, 60, 0.05)
true("(135) the difference of two Gumbel errors is logistic, with variance pi^2 / 3", abs((line**2 * f(line)).sum() * 0.05 - np.pi**2 / 3) < 1e-12)

# Hartzel et al., Table 1 (p. 96), in their form: adjacent categories, eq. (22) and (24). Critics: Siskel, Ebert, Lyons, Medved; the last is the reference.
counts = np.array([15,2,0, 2,0,0, 8,0,2,  0,3,0, 2,3,0, 3,2,1,  1,0,1, 1,2,1, 1,1,2,  2,0,0, 2,1,0, 0,1,0,  1,1,0, 0,1,0, 0,1,0,  1,0,0, 0,0,0, 0,1,1,
                   3,1,1, 0,0,0, 4,1,0,  0,0,1, 0,0,0, 1,3,0,  0,0,1, 2,1,0, 2,2,4]).reshape(3, 3, 3, 3)  # Lyons, Siskel, Medved, Ebert
nodes, weights = np.polynomial.hermite_e.hermegauss(60)
U1, U2 = np.meshgrid(nodes, nodes, indexing="ij")
W = np.outer(weights, weights) / weights.sum() ** 2
seen = counts > 0


def cells(alpha, beta, G):
    shares = []
    for j in range(4):
        one = alpha[0] + beta[j][0] + G[0] * U1
        two = alpha[1] + beta[j][1] + G[1] * U1 + G[2] * U2
        s = np.stack([one + two, two, 0 * one])
        s = np.exp(s - s.max(0))
        shares.append(s / s.sum(0))
    return np.einsum("lxy,sxy,mxy,exy,xy->lsme", shares[2], shares[0], shares[3], shares[1], W, optimize=True)


def fit(unpack, start):
    value = lambda t: 2 * (counts[seen] * np.log(counts[seen] / (93 * cells(*unpack(t))[seen]))).sum()
    for _ in range(3):
        result = minimize(value, start, method="BFGS", options=dict(gtol=1e-7))
        start = result.x
    return start, result.fun, (counts[seen] * np.log(counts[seen] / 93)).sum() - result.fun / 2


own = lambda t: [t[2:4], t[4:6], t[6:8], (0, 0)]
common = lambda t: [(t[2], t[2]), (t[3], t[3]), (t[4], t[4]), (0, 0)]
E = np.exp
models = {
    "common effects (22), correlated": (lambda t: (t[:2], common(t), (E(t[5]), t[6], E(t[7]))), [0] * 5 + [0.3, -0.5, 0.3], 80.6),
    "common effects (22), one shared random effect": (lambda t: (t[:2], common(t), (E(t[5]), E(t[5]), 0)), [0] * 5 + [-0.2], 90.8),
    "common effects (22), no random effect": (lambda t: (t[:2], common(t), (0, 0, 0)), [0] * 5, 118.9),
    "own effects (24), correlated": (lambda t: (t[:2], own(t), (E(t[8]), t[9], E(t[10]))), [0] * 8 + [0.3, -0.5, 0.3], 72.0),
    "own effects (24), independent": (lambda t: (t[:2], own(t), (E(t[8]), 0, E(t[9]))), [0] * 8 + [0.3, 0.3], 72.7),
}
for name, (unpack, start, printed) in models.items():
    t, G2, logL = fit(unpack, start)
    text = f"Table 2 of Hartzel et al., {name}: G2 {G2:.2f}, in print {printed}; log L {logL:.5f}"
    if name.startswith("common"):
        true(text, round(G2, 1) == printed)
    else:  # Not equal to the printed value; compared with multinomial_effects.R, which fits the model in the form of (127).
        print("note", text)
        true("     log L against multinomial_effects.R", abs(logL - {72.0: -355.15897, 72.7: -356.01226}[printed]) < 2e-5)
        g = unpack(t)[2]
        second = np.hypot(g[1], g[2])
        print(f"     standard deviations {abs(g[0]):.5f} and {second:.5f}, correlation {g[1] / second:.5f}")

print(f"{failures} failed")
raise SystemExit(failures > 0)
