"""Symbolic checks of section 15 of Docs/Maths.md: zero-inflated counts with random slopes. Needs SymPy and NumPy.

The rows are those of section 13, checked in zero_inflated_effects.py."""
import sys

import numpy as np
import sympy as sp

from zero_inflated_slopes_grid import CASES, draw

passed = failed = 0


def check(name, difference):
    global passed, failed
    items = list(difference) if isinstance(difference, (list, tuple, sp.MatrixBase)) else [difference]
    good = all(sp.simplify(d) == 0 for d in items)
    passed, failed = passed + good, failed + (not good)
    print("ok  " if good else "FAIL", name, flush=True)


# A variable k with a random slope in both parts, next to a random intercept in both, correlated within each part.
l1, l2, m1, m2, gc, gz = sp.symbols("lambda_1 lambda_2 mu_1 mu_2 gamma_c gamma_z", real=True)
x, xl, zl, b0, bk, g0, gk = sp.symbols("x_k x_l z_l b_0 b_k g_0 g_k", real=True)
C = sp.Matrix([[sp.exp(l1), 0], [gc, sp.exp(l2)]])
Z = sp.Matrix([[sp.exp(m1), 0], [gz, sp.exp(m2)]])
u = sp.Matrix([1, x])
p, q = C.T * u, Z.T * u
sc2, sz2 = sp.expand((p.T * p)[0]), sp.expand((q.T * q)[0])

# (169): the derivatives of the index in the entries, (46).
v = sp.Matrix(sp.symbols("v1 v2", real=True))
index = (u.T * C * v)[0]
check("(169) the derivatives of the index in the entries", [index.diff(l1) - sp.exp(l1) * v[0], index.diff(gc) - x * v[0], index.diff(l2) - sp.exp(l2) * x * v[1]])
check("(169) only the logarithms have second derivatives", [index.diff(l1, 2) - index.diff(l1), index.diff(l2, 2) - index.diff(l2), index.diff(gc, 2), index.diff(l1, gc)])
check("(169) s^2 is u' Sigma u", sc2 - (u.T * C * C.T * u)[0])

# M(zeta, t) with t = s^2 obeys M_t = M'' / 2, so M(zeta, t) = E[F(zeta + s v)] is written as a function with that rule.
z, t = sp.symbols("zeta t", real=True)
eta, zeta = b0 + bk * x + sp.Symbol("b_l", real=True) * xl, g0 + gk * x + sp.Symbol("g_l", real=True) * zl



def D(f, by):
    """The derivative of f(b, g, entries, M0, M1, ...), where Mk stands for the kth derivative of M at (zeta, s_z^2)."""
    out = f.diff(by)
    for k in range(5):
        out += f.diff(Ms[k]) * (Ms[k + 1] * zeta.diff(by) + Ms[k + 2] / 2 * sz2.diff(by))
    return out


Ms = sp.symbols("M0:7", real=True)
E = sp.exp(eta + sc2 / 2)
mean = (1 - Ms[0]) * E
for name, at in (("logistic function", sp.Rational(3, 10)),):  # the rule itself, by numbers, for the logistic function
    F = 1 / (1 + sp.exp(-z))
    grid = np.arange(-9, 9.001, 0.01)
    dF = [sp.lambdify(z, F.diff(z, k) if k else F) for k in range(3)]
    value = lambda k, s2: (dF[k](0.3 + np.sqrt(s2) * grid) * np.exp(-grid**2 / 2)).sum() * 0.01 / np.sqrt(2 * np.pi)
    slope = (value(0, 1.3 + 1e-4) - value(0, 1.3 - 1e-4)) / 2e-4
    check("(57) dM/d(s^2) = M''/2", 0 if abs(slope - value(2, 1.3) / 2) < 1e-8 else 1)

bl, gl = sp.Symbol("b_l", real=True), sp.Symbol("g_l", real=True)
entries = [(l1, sp.exp(l1), 0, 0), (gc, 1, 1, 0), (l2, sp.exp(l2), 1, 1)]  # parameter, a, row, column
others = [(m1, sp.exp(m1), 0, 0), (gz, 1, 1, 0), (m2, sp.exp(m2), 1, 1)]
logm = sp.log(1 - Ms[0]) + eta + sc2 / 2
check("(175) in b and g", [D(logm, bl) - xl, D(logm, gl) + Ms[1] / (1 - Ms[0]) * zl])
check("(175) in the entries of the count part", [D(logm, s) - a * u[k] * p[m] for s, a, k, m in entries])
check("(175) in the entries of the extra-zero part", [D(logm, s) + Ms[2] / (1 - Ms[0]) * a * u[k] * q[m] for s, a, k, m in others])

kc, kz = (C * C.T * u)[1], (Z * Z.T * u)[1]
B = bk + kc
A = E * ((1 - Ms[0]) * B - Ms[1] * gk - Ms[2] * kz)
check("(176) the marginal effect", D(mean, x) - A)
check("(177) in b", [D(A, bl) - A * xl, D(A, bk) - A * x - E * (1 - Ms[0])])
inner = Ms[1] * B + Ms[2] * gk + Ms[3] * kz
check("(177) in g", [D(A, gl) + E * inner * zl, D(A, gk) + E * inner * x + E * Ms[1]])
check("(177) in the entries of the count part",
      [D(A, s) - a * (A * u[l] * p[m] + E * (1 - Ms[0]) * (int(l == 1) * p[m] + C[1, m] * u[l])) for s, a, l, m in entries])
inner = Ms[2] * B + Ms[3] * gk + Ms[4] * kz
check("(177) in the entries of the extra-zero part",
      [D(A, s) + a * E * (inner * u[l] * q[m] + Ms[2] * (int(l == 1) * q[m] + Z[1, m] * u[l])) for s, a, l, m in others])

# (171): no point of a box lies above the bound. 40 random groups of each kind, 20 boxes each, 300 points in each box.
rng = np.random.default_rng(5)
for name, parts in CASES.items():
    worst, loose = np.inf, []
    with np.errstate(all="ignore"):
        for k in range(40):
            group = draw(rng, parts, 1.5, k % 2 == 0)
            start = group.turn(np.zeros(group.d))
            M0, H = start + rng.normal(size=(20, group.d)) * 3, np.exp(rng.uniform(np.log(1e-3), np.log(4), (20, group.d)))
            top = group.bound(M0, H)
            for i in range(20):
                corner = rng.integers(0, 2, (100, group.d)) * 2 - 1
                inside = group.G(M0[i] + H[i] * np.vstack([rng.uniform(-1, 1, (200, group.d)), corner]))
                worst = min(worst, (top[i] - inside.max()) / max(1, abs(top[i])))
            small = np.full((20, group.d), 1e-6)
            loose.append(np.abs((group.bound(M0, small) - group.G(M0)) / np.maximum(1, np.abs(group.G(M0)))).max())
    check(f"(171) {name}: never above the bound (closest {worst:.1e}), and exact for tiny boxes ({max(loose):.0e})", 0 if worst > -1e-10 and max(loose) < 1e-3 else 1)

print(f"{passed} ok, {failed} failed")
sys.exit(failed > 0)
