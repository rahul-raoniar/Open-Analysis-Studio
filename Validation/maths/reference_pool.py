# Trial for Docs/Maths.md, section 36: the units with the intervention come from the same list as the reference units. Compares three ways to get the expected number.
#   python3 reference_pool.py <data sets> <processes> gamma,log-normal
import sys, warnings, numpy as np
from multiprocessing import Pool
from scipy.optimize import minimize
from scipy.special import gammaln, digamma
warnings.simplefilter("ignore"); Z = 1.959963984540054; B, AF, TREND = 4, 4, 1.15

def nb(X, y, unit):                                   # NB2 for each row; errors clustered by unit; the last parameter is log alpha
    def parts(p):
        m = np.exp(X @ p[:-1]); r = np.exp(-p[-1])
        ll = gammaln(y + r) - gammaln(r) + r*np.log(r/(r + m)) + y*np.log(m/(r + m))
        gr = digamma(y + r) - digamma(r) + np.log(r/(r + m)) + 1 - (y + r)/(r + m)
        return ll.sum(), np.c_[X*((y - m)/(1 + m/r))[:, None], -r*gr]
    return fit(parts, np.r_[np.log(y.mean()), np.zeros(X.shape[1] - 1), -1.], unit)

def panel(X, y, unit, n):                             # one gamma level for each unit, shared by all its rows
    Y = np.bincount(unit, y, n)
    def parts(p):
        m = np.exp(X @ p[:-1]); r = np.exp(-p[-1]); M = np.bincount(unit, m, n); q = (Y + r)/(r + M)
        ll = (gammaln(Y + r) - gammaln(r) + r*np.log(r) - (Y + r)*np.log(r + M)).sum() + y @ (X @ p[:-1])
        gr = digamma(Y + r) - digamma(r) + np.log(r) + 1 - np.log(r + M) - q
        G = np.column_stack([np.bincount(unit, (y - q[unit]*m)*X[:, j], n) for j in range(X.shape[1])])
        return ll, np.c_[G, -r*gr]
    return fit(parts, np.r_[np.log(y.mean()), np.zeros(X.shape[1] - 1), -1.], np.arange(n))

def fit(parts, p, unit):
    f = lambda p: (lambda a: (-a[0], -a[1].sum(0)))(parts(p))
    o = minimize(f, p, jac=True, method="BFGS", options=dict(gtol=1e-6)); p = o.x; k = len(p); H = np.zeros((k, k))
    for j in range(k):
        e = np.zeros(k); e[j] = 1e-5; H[j] = (f(p + e)[1] - f(p - e)[1])/2e-5
    I = np.linalg.inv((H + H.T)/2); s = parts(p)[1]; n = unit.max() + 1
    U = np.column_stack([np.bincount(unit, s[:, j], n) for j in range(k)]); G = (np.abs(U).sum(1) > 0).sum()
    if np.abs(f(p)[1]).max() > 1e-2 or not -12 < p[-1] < 6: raise ValueError
    return p, I @ (U.T @ U) @ I*G/(G - 1), I

def one(a):
    seed, pick, n, t, theta, law = a; rng = np.random.default_rng([seed, n, int(theta*10), len(pick), len(law)])
    x = rng.normal(size=n); P0 = np.exp(0.6 + 0.35*x); al = 0.35
    u = rng.gamma(1/al, al, n) if law == "gamma" else np.exp(rng.normal(size=n)*np.log(1 + al)**.5 - np.log(1 + al)/2)
    kb = rng.poisson((u*P0)[:, None], (n, B)); K = kb.sum(1); order = np.argsort(-K - rng.random(n)*.5)
    T = np.zeros(n, bool); T[order[:t] if pick == "all highest" else rng.choice(order[:2*t], t, False) if pick == "half highest" else rng.choice(n, t, False)] = True
    la = rng.poisson((u*P0*TREND*np.where(T, theta, 1))[:, None], (n, AF)); L = la.sum(1); R = ~T; out = []
    def add(ratio, v): out.append((ratio, abs(np.log(ratio*(1 + v)/theta)) < Z*(1/L[T].sum() + v)**.5))
    def eb(p, X1, d, who):                            # sums (289), (290), with the derivatives of (291)
        P = B*np.exp(p[0] + p[1]*x[who]); A = AF*np.exp(p[0] + p[1]*x[who] + d); w = 1/(1 + np.exp(p[-1])*P); E = w*P + (1 - w)*K[who]; S = E*A/P
        XA, XB = X1(who, 1), X1(who, 0)
        return S.sum(), ((A/P)**2*(1 - w)*E).sum(), np.r_[(S[:, None]*(XA - (1 - w)[:, None]*XB)).sum(0), np.exp(p[-1])*(A*(K[who] - P)*w**2).sum()]
    try:
        # (291): the other units, before and after
        i = np.flatnonzero(R); X = np.c_[np.ones(8*len(i)), np.repeat(x[i], 8), np.tile(np.r_[np.zeros(B), np.ones(AF)], len(i))]
        p, C, _ = nb(X, np.c_[kb, la][i].ravel().astype(float), np.repeat(np.arange(len(i)), 8))
        S, V, g = eb(p, lambda w, a: np.c_[np.ones(w.sum()), x[w], np.full(w.sum(), a)], p[2], T); v = (V + g @ C @ g)/S**2; add(L[T].sum()/S/(1 + v), v)
        # (292) to (294): all units before the start, and the change of the others against their own expected numbers
        p, C, _ = nb(np.c_[np.ones(B*n), np.repeat(x, B)], kb.ravel().astype(float), np.repeat(np.arange(n), B))
        X1 = lambda w, a: np.c_[np.ones(w.sum()), x[w]]
        S, V, g = eb(p, X1, 0, T); SC, VC, gC = eb(p, X1, 0, R); N = L[R].sum(); h = g/S - gC/SC
        v = V/S**2 + 1/N + VC/SC**2 + h @ C @ h; add(L[T].sum()/(S*N/SC)/(1 + v), v)
        # One model of all counts, with a gamma level for each unit
        o = np.ones(n); z = 0*o; X = np.r_[np.c_[o, x, z, z], np.c_[o, x, o, T]]; X = X.astype(float)
        p, CR, CM = panel(np.c_[X], np.r_[K, L].astype(float), np.r_[np.arange(n), np.arange(n)], n)
        for c in (CM, CR): out.append((np.exp(p[3]), abs(p[3] - np.log(theta)) < Z*c[3, 3]**.5))
    except (ValueError, np.linalg.LinAlgError): return None
    return out

if __name__ == "__main__":
    reps = int(sys.argv[1]); print("mean ratio, share of 95% limits that hold the true one; trend +15%")
    print(f"{'':58}{'other units':>16}{'all, before':>16}{'one model':>16}{'  robust':>8}")
    with Pool(int(sys.argv[2])) as pool:
        for law in sys.argv[3].split(","):
            for pick in ("any", "half highest", "all highest"):
                for n, t in ((150, 25), (520, 20)):
                    for theta in (0.8, 1.0):
                        r = pool.map(one, [(s, pick, n, t, theta, law) for s in range(reps)], chunksize=10); q = np.array([a for a in r if a], float)
                        m = q.mean(0); print(f"{law:10} {pick:12} {t} of {n} units, true {theta:.1f} ({len(q)})".ljust(58) + "".join(f"{m[j,0]:>8.3f} {100*m[j,1]:5.1f}% " for j in range(3)) + f"{100*m[3,1]:6.1f}%", flush=True)
