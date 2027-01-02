# Checks of the equations for counts before and after with a comparison group, and of how often the limits hold the true effect.
# Run: python3 comparison_group.py
import numpy as np, sympy as sp
rng = np.random.default_rng(20270101)
def near(name, a, b, tol):
    ok = np.max(np.abs(np.asarray(a, float) - np.asarray(b, float))) <= tol
    print("ok  " if ok else "FAIL", name); assert ok

# The delta method for the corrected ratio, with the correction held fixed.
lam, pi, Vl, Vp = sp.symbols("lambda pi V_l V_p", positive=True)
c = 1 / (1 + Vp / pi**2); held = sp.Symbol("c", positive=True)
ratio = held * lam / pi
variance = (sp.diff(ratio, lam)**2 * Vl + sp.diff(ratio, pi)**2 * Vp).subs(held, c)
squared = (lam / pi)**2 * (Vl / lam**2 + Vp / pi**2) / (1 + Vp / pi**2)**2
near("the squared factor is the delta method with the uncorrected ratio", float(sp.simplify(variance - squared)), 0, 0)
# The correction removes the second-order bias of 1/pi.
e = sp.Symbol("e"); second = sp.diff(1 / (pi + e), e, 2).subs(e, 0) * Vp / 2
near("E[1/pi-hat] = (1 + V/pi^2)/pi to second order", float(sp.simplify(second - Vp / pi**3)), 0, 0)
m = 12.0; k = np.arange(0, 200); logp = k * np.log(m) - m - np.array([sum(np.log(np.arange(1, j + 1))) for j in k])
near("E[1/(M + 1)] = (1 - exp(-m))/m", np.sum(np.exp(logp) / (k + 1)), (1 - np.exp(-m)) / m, 1e-12)
near("the limits printed by Persaud & Lyon (2007, p. 552), 3 decimals", np.round([1.045 - 1.96 * .15, 1.045 + 1.96 * .15], 3), [.751, 1.339], 1e-9)

def effect(L, v):
    pi, v = v
    raw = L / pi; q = 1 / L + v; f = 1 + v; t = raw / f
    return t, {"squared": raw * np.sqrt(q) / f, "not squared": raw * np.sqrt(q / f), "squared, corrected ratio": t * np.sqrt(q) / f}, np.sqrt(q)
def coverage(L, v, theta, z=1.959964):
    t, s, l = effect(L, v)
    out = [np.mean(np.abs(t - theta) <= z * x) for x in s.values()]
    return t, out + [np.mean(np.abs(np.log(t / theta)) <= z * l)]

print("\nNo drift. Share of 95% limits that hold the true ratio")
print(f"{'treated, comparison':>20} {'ratio':>6} {'mean':>6}  squared  not sq.  sq. of corrected   log")
R = 200000
for mk, mm in [(10, 20), (20, 50), (50, 200), (200, 1000)]:
    for theta in (1.0, 0.7):
        K, M, L, N = (rng.poisson(x, R) for x in (mk, mm, 1.2 * mk * theta, 1.2 * mm))
        ok = (K > 0) & (M > 0) & (L > 0) & (N > 0); K, M, L, N = (x[ok] for x in (K, M, L, N))
        t, c = coverage(L, (K * N / (M + 1), 1 / K + 1 / M + 1 / N), theta)
        print(f"{mk:>9} {mm:>10} {theta:>6} {t.mean():6.3f}  " + "  ".join(f"{100*x:6.1f}%" for x in c))

print("\nGroups that drift: P periods before, 3 after, deviations of the log ratio, standard deviation 0.15 (own in each period, or a walk)")
print("  counts per period 60 and 240; share of 95% log limits that hold the ratio 0.8, and how often the drift variance is 0")
R = 20000
for kind in ("own", "walk"):
    for sd in (0, .15):
        for P in (3, 5, 8):
            T = P + 3; u = rng.normal(0, sd, (R, T)); u = np.cumsum(u, 1) if kind == "walk" else u
            a = rng.poisson(60 * np.exp(u) * np.where(np.arange(T) >= P, .8, 1)); b = rng.poisson(240, (R, T))
            x, y = a[:, :P], b[:, :P]
            o = x[:, :-1] * y[:, 1:] / (y[:, :-1] * x[:, 1:]) / (1 + 1 / y[:, :-1] + 1 / x[:, 1:])
            s = o.var(1, ddof=1); noise = np.mean(1 / x[:, :-1] + 1 / x[:, 1:] + 1 / y[:, :-1] + 1 / y[:, 1:], 1)
            n = P - 1; w1 = np.maximum(0, s - noise); w2 = np.maximum(0, s / (1 + 1 / n) - noise)
            K, M, L, N = x.sum(1), y.sum(1), a[:, P:].sum(1), b[:, P:].sum(1)
            pi = K * (N / 3) / ((M + 1) / P) * 3 / P; base = 1 / K + 1 / M + 1 / N
            r = [coverage(L, (pi, base + w), .8)[1][3] for w in (0, w1, w2)]
            print(f"  {kind:5} sd {sd:4} P {P}: without {100*r[0]:5.1f}%  with {100*r[1]:5.1f}%  with, corrected for shared counts {100*r[2]:5.1f}%   zero {100*np.mean(w1 == 0):.0f}%")
