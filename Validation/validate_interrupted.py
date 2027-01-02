"""Reference results from Python for interrupted time series. Prints key,value pairs.
    python3 validate_interrupted.py <folder with programme.csv>

The errors that depend on each other are handled by turning the series into one with independent errors (Prais & Winsten 1954), where the app and the
R script use the inverse of their covariance. Newey-West errors come from statsmodels. Derivatives are numerical."""
import sys
import numpy as np, pandas as pd, scipy.optimize as opt, scipy.stats as st, statsmodels.api as sm

d = pd.read_csv(sys.argv[1] + "/programme.csv")
n, t, month = len(d), np.arange(1, len(d) + 1), d.month.str[:7].tolist()


def derivative(f, x, i, h):
    """Central differences at four widths, each step taking away the next power of the error."""
    def one(s):
        a, b = np.array(x, float), np.array(x, float)
        a[i] += s
        b[i] -= s
        return (f(a) - f(b)) / (2 * s)
    row = [one(h / 2 ** j) for j in range(4)]
    for m in range(1, 4):
        row = [(4 ** m * row[j + 1] - row[j]) / (4 ** m - 1) for j in range(len(row) - 1)]
    return row[0]


def report(name, change, errors, lags=None, transition=0, season=None, predictors=(), comparison=False, log=False):
    def put(key, v): print(f"{name}.{key.replace(', ', ' ')},{float(v):.17g}")
    turn, back = (np.log, np.exp) if log else (np.asarray, lambda x: x)
    other = np.asarray(turn(d.elsewhere), float) if comparison else np.zeros(n)
    y = np.asarray(turn(d.admissions), float) - other
    first = month.index("2020-07")
    s = first + transition
    columns = [("Constant", np.ones(n)), ("Trend before", t)]
    if change != "slope": columns.append(("Change in level", t > s))
    if change != "level": columns.append(("Change in slope", np.maximum(0, t - s - 1)))
    own = list(range(2, len(columns)))
    if season: columns += [(f"Season {j + 1}", (t - 1) % season == j) for j in range(1, season)]
    columns += [(v, d[v]) for v in predictors] + [(f"Introduction, {month[j]}", t == j + 1) for j in range(first, s)]
    X = np.column_stack([np.asarray(c, float) for _, c in columns])
    k, size = X.shape[1], np.linalg.norm(X, axis=0)
    Z, rho = X / size, 0.0

    def turned(r, x):
        """The series with independent errors."""
        x = x.reshape(n, -1)
        return np.vstack([np.sqrt(1 - r * r) * x[:1], x[1:] - r * x[:-1]])

    def pieces(r):
        q, triangle = np.linalg.qr(turned(r, Z))
        v = turned(r, y)[:, 0]
        b = np.linalg.solve(triangle, q.T @ v)
        return b, v - q @ (q.T @ v), np.linalg.inv(triangle) @ np.linalg.inv(triangle).T, 2 * np.sum(np.log(np.abs(np.diag(triangle))))

    if errors == "related":
        plain = np.linalg.slogdet(Z.T @ Z)[1]

        def likelihood(p):
            _, e, _, determinant = pieces(p[0])
            return -0.5 * ((n - k) * (np.log(2 * np.pi) + p[1]) + e @ e / np.exp(p[1]) - np.log(1 - p[0] ** 2) + determinant - plain)

        def best(r):
            e = pieces(r)[1]
            return np.log(e @ e / (n - k))
        rho = opt.minimize_scalar(lambda r: -likelihood([r, best(r)]), bounds=(-0.99, 0.99), method="bounded", options={"xatol": 1e-10}).x
        slope = lambda r: derivative(lambda p: likelihood([p[0], best(p[0])]), [r], 0, 0.02)
        rho = opt.brentq(slope, rho - 1e-3, rho + 1e-3, xtol=1e-14)
        p = [rho, best(rho)]
        H = np.array([[derivative(lambda a: derivative(likelihood, a, j, 0.02), p, i, 0.02) for j in range(2)] for i in range(2)])
        A = np.linalg.inv(-(H + H.T) / 2)
        b, e, inverse, _ = pieces(rho)
        variance = e @ e / (n - k)
        V = variance * inverse
        put("loglik", likelihood(p)); put("rho[Autocorrelation ρ]", rho); put("rho.se[Autocorrelation ρ]", np.sqrt(A[0, 0]))

        def degrees(w):
            f = lambda a: np.exp(a[1]) * w @ pieces(a[0])[2] @ w
            g = np.array([derivative(f, p, i, 0.02) for i in range(2)])
            return min(n - k, max(2, 2 * f(p) ** 2 / (g @ A @ g)))
    else:
        if errors == "newey":
            lags = int(4 * (n / 100) ** (2 / 9)) if lags is None else lags
            fit = sm.OLS(y, Z).fit(cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": True})
            put("lags", lags)
        else:
            fit = sm.OLS(y, Z).fit()
        b, V, variance = fit.params, fit.cov_params(), fit.ssr / (n - k)
        degrees = lambda w: n - k
        put("loglik", fit.llf); put("r2", 1 - fit.ssr / np.sum((y - y.mean()) ** 2))
    put("variance", variance)

    def one(w):
        w = w / size
        v, f = w @ b, degrees(w)
        se = np.sqrt(w @ V @ w)
        return v, se, 2 * st.t.sf(abs(v / se), f), v - st.t.ppf(0.975, f) * se, f, v + st.t.ppf(0.975, f) * se

    def show(part, label, e):
        for key, v in zip(("", ".se", ".p", ".lower", ".df"), e):
            if v is not None and (key != ".p" or v > 1e-30): put(f"{part}{key}[{label}]", v)
    for j in range(k): show("coef", columns[j][0], one(np.eye(k)[j]))

    def without(z):
        z = z.copy()
        z[own] = 0
        return z
    if change != "level": show("effect", "Trend after", one(np.eye(k)[1] + np.eye(k)[own[-1]]))
    average, rows = X[s:].mean(axis=0), []
    if change != "slope": rows.append(("Effect" if change == "level" else f"Effect at {month[s]}", X[s]))
    if change != "level": rows += [(f"Average effect, {month[s]} to {month[-1]}", average), (f"Effect at {month[-1]}", X[-1])]
    for label, z in rows:
        w = z - without(z)
        e = one(w)
        show("effect", label, e)
        if log:
            show("share", label, (100 * np.expm1(e[0]), 100 * np.exp(e[0]) * e[1], None, 100 * np.expm1(e[3]), e[4]))
        elif not comparison:
            base = without(average if change == "level" else z)
            expected, value = base @ (b / size), w @ (b / size)
            e = one(100 * (w * expected - value * base) / expected ** 2)
            show("share", label, (100 * value / expected, e[1], None, 100 * value / expected - st.t.ppf(0.975, e[4]) * e[1], e[4]))
    fitted = Z @ b
    u = y - fitted
    for i in (1, 60, 96):
        put(f"fitted[{i}]", back(fitted[i - 1] + other[i - 1]))
        put(f"residual[{i}]", turned(rho, u)[i - 1, 0])
    for i in (60, 96):
        e = one(without(X[i - 1]))
        put(f"expected[{i}]", back(e[0] + other[i - 1]))
        if not comparison: put(f"expected.lower[{i}]", back(e[3]))
        e = one(X[i - 1] - without(X[i - 1]))
        put(f"path[{i}]", e[0])
        put(f"path.upper[{i}]", e[5])


report("plain", "both", "related")
report("season", "both", "related", season=12, predictors=["temperature"])
report("transition", "level", "related", transition=3, predictors=["temperature"])
report("newey", "both", "newey", season=12)
report("newey.7", "both", "newey", lags=7, transition=2)
report("independent", "slope", "none", season=4)
report("log", "both", "related", season=12, log=True)
report("log.comparison", "both", "related", comparison=True, log=True)
report("comparison", "both", "newey", comparison=True)
report("comparison.related", "slope", "related", comparison=True)
