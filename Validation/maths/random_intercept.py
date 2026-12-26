"""Symbolic checks of the random intercept section of Docs/Maths.md. Needs SymPy.

Every line compares a formula in that file with what SymPy gets by differentiating the
definition. The script fails if any difference is not exactly zero.
"""
import sys

import sympy as sp

failures = 0


def check(name, difference):
    global failures
    zero = sp.simplify(sp.expand(difference.doit() if hasattr(difference, "doit") else difference)) == 0
    failures += not zero
    print(f"{'ok  ' if zero else 'FAIL'} {name}")


eta, v, lam = sp.symbols("eta v lambda", real=True)
sigma = sp.symbols("sigma", positive=True)
density = sp.exp(-v**2 / 2) / sp.sqrt(2 * sp.pi)


def same_order(expression):
    """Writes each mixed partial derivative in one order, which SymPy does not do for unknown functions."""
    def symbol(sub):
        d, point = sub.expr, dict(zip(sub.variables, sub.point))
        function = d.expr
        orders = [0] * len(function.args)
        for variable, count in d.variable_count:
            orders[function.args.index(variable)] += count
        return sp.Function(f"{function.func}_{'_'.join(map(str, orders))}")(*[a.subs(point) for a in function.args])
    return expression.replace(lambda t: isinstance(t, sp.Subs) and isinstance(t.expr, sp.Derivative), symbol)


def Phi(z):
    return (1 + sp.erf(z / sp.sqrt(2))) / 2


# Rows: eq. 5 and 6.
for y in (1, 0):
    q = 2 * y - 1
    z = q * eta
    p = 1 / (1 + sp.exp(-eta))
    ll = -sp.log(1 + sp.exp(-z))
    check(f"logit, y = {y}: l is log P(y)", sp.exp(ll) - (p if y else 1 - p))
    check(f"logit, y = {y}: first derivative", sp.diff(ll, eta) - q / (1 + sp.exp(z)))
    check(f"logit, y = {y}: first derivative is y - p", sp.diff(ll, eta) - (y - p))
    check(f"logit, y = {y}: second derivative", sp.diff(ll, eta, 2) + p * (1 - p))
    ll = sp.log(Phi(z))
    m = density.subs(v, z) / Phi(z)
    check(f"probit, y = {y}: first derivative", sp.diff(ll, eta) - q * m)
    check(f"probit, y = {y}: second derivative", sp.diff(ll, eta, 2) + m * (m + z))

# Slopes of the probability: eq. 18.
F = 1 / (1 + sp.exp(-eta))
f = sp.diff(F, eta)
check("logistic density f = p(1 - p)", f - F * (1 - F))
check("logistic f' = f(1 - 2p)", sp.diff(f, eta) - f * (1 - 2 * F))
check("logistic f'' = f(1 - 6f)", sp.diff(f, eta, 2) - f * (1 - 6 * f))
g = density.subs(v, eta)
check("normal f' = -eta f", sp.diff(g, eta) + eta * g)
check("normal f'' = (eta^2 - 1) f", sp.diff(g, eta, 2) - (eta**2 - 1) * g)

# A group's gradient and Hessian, eq. 9 to 13. The rows' log-likelihoods are left as unknown functions
# of the index and of two extra parameters, so this holds for any RowLikelihood. The integral
# is a sum over nodes with any weights: two rows, two nodes and one variable show every term.
b, a, c = sp.symbols("b a c", real=True)
x = sp.symbols("x1:3", real=True)
nodes, weights = sp.symbols("v1:3", real=True), sp.symbols("w1:3", positive=True)
rows = [sp.Function(f"l{i + 1}") for i in range(2)]
e, r1, r2 = sp.symbols("e r1 r2", real=True)
parameters = (b, a, c, lam)
s = sp.exp(lam)
joint = [sum(rows[i](x[i] * b + s * node, a, c) for i in range(2)) for node in nodes]
total = sum(w * sp.exp(j) for w, j in zip(weights, joint))
value = sp.log(total)


def partial(i, node, *orders):
    """A derivative of row i's log-likelihood in its index (e) and extra parameters (r1, r2)."""
    d = sp.diff(rows[i](e, r1, r2), *orders)
    return d.subs({e: x[i] * b + s * node, r1: a, r2: c}).doit()


def average(terms):
    return sum(w * sp.exp(j) * t for w, j, t in zip(weights, joint, terms)) / total


scores, seconds = [], []
for node in nodes:
    u = s * node
    index = [x[0], x[1]]
    first = [partial(i, node, e) for i in range(2)]
    second = [partial(i, node, e, 2) for i in range(2)]
    scores.append([sum(first[i] * index[i] for i in range(2)), sum(partial(i, node, r1) for i in range(2)),
                   sum(partial(i, node, r2) for i in range(2)), u * sum(first)])
    h = sp.zeros(4, 4)
    h[0, 0] = sum(second[i] * index[i]**2 for i in range(2))
    h[3, 3] = u**2 * sum(second) + u * sum(first)
    h[0, 3] = u * sum(second[i] * index[i] for i in range(2))
    for k, r in ((1, r1), (2, r2)):
        h[0, k] = sum(partial(i, node, e, r) * index[i] for i in range(2))
        h[k, k] = sum(partial(i, node, r, 2) for i in range(2))
        h[k, 3] = u * sum(partial(i, node, e, r) for i in range(2))
    h[1, 2] = sum(partial(i, node, r1, r2) for i in range(2))
    seconds.append(h)
names = ("b", "extra a", "extra b", "log sigma")
gradient = [average([score[k] for score in scores]) for k in range(4)]
for k in range(4):
    check(f"group gradient: {names[k]}", sp.diff(value, parameters[k]) - gradient[k])
for j in range(4):
    for k in range(j, 4):
        formula = (average([h[j, k] for h in seconds]) + average([t[j] * t[k] for t in scores])
                   - gradient[j] * gradient[k])
        check(f"group Hessian: {names[j]}, {names[k]}", same_order((sp.diff(value, parameters[j], parameters[k]) - formula).doit()))

# Around sigma = 0, eq. 15: only the first two derivatives S and H of the group matter up to sigma^2.
S, H, K3 = sp.symbols("S H K3", real=True)
u = sp.symbols("u", real=True)
t = sp.symbols("t", real=True)
moment = sp.series(sp.exp(S * t * v + H * t**2 * v**2 / 2 + K3 * t**3 * v**3 / 6), t, 0, 3).removeO()
marginal = sp.integrate(sp.expand(moment) * density, (v, -sp.oo, sp.oo))
gain = sp.series(sp.log(marginal), t, 0, 3).removeO()
check("log-likelihood near sigma = 0", sp.expand(gain) - t**2 * (S**2 + H) / 2)

# Averages over the random intercept: eq. 17 and 19. The density of u = sigma v solves the heat equation, so a
# derivative in log(sigma) is sigma^2 times the second derivative in the index.
normal = sp.exp(-u**2 / (2 * sigma**2)) / (sigma * sp.sqrt(2 * sp.pi))
check("d/d log(sigma) of the density of u", sigma * sp.diff(normal, sigma) - sigma**2 * sp.diff(normal, u, 2))
shrink = 1 / sp.sqrt(1 + sigma**2)
inside = sp.integrate(sp.expand(density.subs(v, eta + sigma * v) * density).simplify(), (v, -sp.oo, sp.oo))
check("probit: the average of phi is a phi(a eta)", sp.simplify(inside).rewrite(sp.erf) - shrink * density.subs(v, shrink * eta))
M = Phi(shrink * eta)
check("probit: dM/d log(sigma) = sigma^2 M''", sigma * sp.diff(M, sigma) - sigma**2 * sp.diff(M, eta, 2))
check("probit: Phi(a eta) at sigma = 0", M.subs(sigma, 0) - Phi(eta))

# Intraclass correlation, eq. 16.
C = sp.symbols("C", positive=True)
rho = sp.exp(2 * lam) / (sp.exp(2 * lam) + C)
check("d rho / d log(sigma) = 2 rho (1 - rho)", sp.diff(rho, lam) - 2 * rho * (1 - rho))
logistic = sp.exp(-u) / (1 + sp.exp(-u))**2
variance = sp.Integral(u**2 * logistic, (u, -sp.oo, sp.oo)).evalf(20)
close = abs(variance - (sp.pi**2 / 3).evalf(20)) < 1e-15
failures += not close
print(f"{'ok  ' if close else 'FAIL'} the logistic distribution has variance pi^2/3 (numerically, to 1e-15)")

print(f"\n{failures} failures")
sys.exit(failures > 0)
