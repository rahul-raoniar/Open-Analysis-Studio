# Checks of the Empirical Bayes equations, and a trial of the bias and the limits when sites are chosen for their high counts.
# Run: python3 empirical_bayes.py
import numpy as np, scipy.integrate as si, scipy.stats as st, statsmodels.api as sm, warnings
from concurrent.futures import ProcessPoolExecutor
def near(name, a, b, tol):
    ok = np.max(np.abs(np.asarray(a, float) / np.asarray(b, float) - 1)) <= tol
    print("ok  " if ok else "FAIL", name); assert ok

def site(b, alpha, XB, XA, K):
    mB, mA = np.exp(XB @ b), np.exp(XA @ b); P, A = mB.sum(), mA.sum(); w = 1 / (1 + alpha * P); E = w * P + (1 - w) * K
    return P, A, w, E, E * A / P, (A / P)**2 * (1 - w) * E, mB @ XB / P, mA @ XA / A

def checks():
    rng = np.random.default_rng(1); b = np.array([.4, .3]); alpha = .6
    XB = np.c_[np.ones(3), rng.normal(size=3)]; XA = np.c_[np.ones(4), rng.normal(size=4)]; K = 11
    P, A, w, E, pi, V, xB, xA = site(b, alpha, XB, XA, K)
    f = lambda u: st.gamma.pdf(u, 1 / alpha, scale=alpha) * st.poisson.pmf(K, u * P)
    I = [si.quad(lambda u: u**j * f(u), 0, 40, epsabs=0, epsrel=1e-12, limit=400, points=[1, 3])[0] for j in range(3)]
    near("the mean of the posterior", I[1] / I[0] * P, E, 1e-9)
    near("the variance of the posterior", (I[2] / I[0] - (I[1] / I[0])**2) * P * P, (1 - w) * E, 1e-8)
    h = 1e-5; g = [(site(b + h * d, alpha, XB, XA, K)[4] - site(b - h * d, alpha, XB, XA, K)[4]) / (2 * h) for d in np.eye(2)]
    near("the derivative by b", g, pi * (xA - (1 - w) * xB), 1e-7)
    near("the derivative by alpha", (site(b, alpha + h, XB, XA, K)[4] - site(b, alpha - h, XB, XA, K)[4]) / (2 * h), A * (K - P) * w * w, 1e-7)
    near("alpha near 0 gives the model alone", site(b, 1e-12, XB, XA, K)[3], P, 1e-9)
    near("a large alpha gives the count alone", site(b, 1e12, XB, XA, K)[3], K, 1e-9)

def trial(a):
    seed, n, theta, chosen = a; warnings.simplefilter("ignore"); rng = np.random.default_rng(seed)
    b = np.array([1.1, .5, .15]); alpha = .5; z = 1.959964
    def sites(m):
        x = rng.normal(size=m); u = rng.gamma(1 / alpha, alpha, m); return x, u, np.exp(b[0] + b[1] * x)
    x, u, mu = sites(n); K, L = rng.poisson(u * mu), rng.poisson(u * mu * np.exp(b[2]))
    X = np.r_[np.c_[np.ones(n), x, np.zeros(n)], np.c_[np.ones(n), x, np.ones(n)]]
    try:
        fit = sm.NegativeBinomial(np.r_[K, L], X).fit(disp=0, method="bfgs", maxiter=200, cov_type="cluster", cov_kwds={"groups": np.tile(np.arange(n), 2)})
    except Exception: return None
    p, C = fit.params, fit.cov_params()
    if not (np.all(np.isfinite(C)) and p[-1] > 1e-4): return None
    tx, tu, tm = sites(4000); k = rng.poisson(tu * tm); pick = (np.flatnonzero(k >= 6) if chosen else np.arange(4000))[:30]
    tx, tu, tm, k = tx[pick], tu[pick], tm[pick], k[pick]; after = rng.poisson(tu * tm * np.exp(b[2]) * theta).sum()
    P = np.exp(p[0] + p[1] * tx); A = P * np.exp(p[2]); w = 1 / (1 + p[3] * P); E = w * P + (1 - w) * k
    pi = E * A / P; V = np.sum((A / P)**2 * (1 - w) * E)
    XB = np.c_[np.ones(30), tx, np.zeros(30)]; XA = XB + [0, 0, 1]
    g = np.r_[(pi[:, None] * (XA - (1 - w)[:, None] * XB)).sum(0), np.sum(A * (k - P) * w * w)]
    def res(pi, V):
        v = V / pi**2; raw = after / pi; q = 1 / after + v; t = raw / (1 + v)
        return [t, abs(t - theta) <= z * raw * np.sqrt(q) / (1 + v), abs(t - theta) <= z * raw * np.sqrt(q / (1 + v)), abs(np.log(t / theta)) <= z * np.sqrt(q)]
    S, M, N = k.sum(), K.sum(), L.sum()
    c = S * N / (M + 1); return res(S, S) + res(c, c * c * (1 / S + 1 / M + 1 / N)) + res(pi.sum(), V) + res(pi.sum(), V + g @ C @ g)

if __name__ == "__main__":
    checks(); R = 1000
    print("\n30 treated sites, each with 6 or more events before, or any. Mean ratio, and share of 95% limits that hold the truth: squared / not squared / log")
    with ProcessPoolExecutor(4) as pool:
        for chosen in (True, False):
            for n in (50, 200, 500):
                for theta in (1.0, .8):
                    r = [x for x in pool.map(trial, [(hash((n, theta, chosen)) % 10**9 + i, n, theta, chosen) for i in range(R)], chunksize=25) if x]
                    a = np.mean(np.array(r, float), 0)
                    print(f"{'high counts' if chosen else 'any count':>11}, {n:3} reference sites, ratio {theta}, {len(r)} fitted")
                    for j, name in enumerate(("naive", "comparison group", "Empirical Bayes", "EB with model error")):
                        q = a[4 * j:4 * j + 4]; print(f"    {name:20} {q[0]:.3f}   {100*q[1]:.1f}% / {100*q[2]:.1f}% / {100*q[3]:.1f}%", flush=True)
