"""Checks of the Cox model with a normal random intercept (shared frailty). Docs/Maths.md, section 20.
    python3 -B cox_frailty.py            derivatives, and the approximation against importance sampling
    python3 -B cox_frailty.py write DIR  data and results for cox_frailty.R
"""
import sys
import numpy as np
from scipy.optimize import minimize_scalar


def partial(eta, time, event, derivatives=True):
    """Efron's partial log-likelihood in the indices of the rows, with its gradient and Hessian."""
    n, value, gradient, hessian = len(eta), 0.0, np.zeros(len(eta)), np.zeros((len(eta), len(eta)))
    w = np.exp(eta)
    for t in np.unique(time[event == 1]):
        risk, tied = time >= t, (time == t) & (event == 1)
        d = tied.sum()
        value += eta[tied].sum()
        gradient[tied] += 1
        for l in range(d):
            v = w * (risk - l / d * tied)
            total = v.sum()
            value -= np.log(total)
            if derivatives:
                p = v / total
                gradient -= p
                hessian -= np.diag(p) - np.outer(p, p)
    return (value, gradient, hessian) if derivatives else value


def inner(sigma, X, Z, time, event):
    """The largest penalized partial likelihood over b and v, with v = sigma u."""
    p, q = X.shape[1], Z.shape[1]
    A, theta = np.hstack([X, sigma * Z]), np.zeros(p + q)
    penalty = np.diag(np.r_[np.zeros(p), np.ones(q)])
    def f(t): return partial(A @ t, time, event, False) - t[p:] @ t[p:] / 2
    now = f(theta)
    for _ in range(100):
        _, g, h = partial(A @ theta, time, event)
        gradient, curvature = A.T @ g - penalty @ theta, penalty - A.T @ h @ A
        step = np.linalg.solve(curvature, gradient)
        if abs(gradient @ step) < 1e-20: break
        size = 1.0
        while f(theta + size * step) < now - 1e-12 and size > 1e-9: size /= 2
        theta = theta + size * step
        now = f(theta)
    _, _, h = partial(A @ theta, time, event)
    return theta, now, penalty - A.T @ h @ A


def laplace(sigma, *data):
    p = data[0].shape[1]
    theta, value, curvature = inner(sigma, *data)
    return value - np.linalg.slogdet(curvature[p:, p:])[1] / 2


def simulate(seed, groups, size, sigma, tied, censored=0.3):
    r = np.random.default_rng(seed)
    g = np.repeat(np.arange(groups), size)
    X = np.c_[r.normal(size=len(g)), r.random(len(g)) < 0.4].astype(float)
    t = r.exponential(np.exp(-(X @ [0.5, -0.4] + sigma * r.normal(size=groups)[g])))
    c = r.exponential(1 / censored * np.median(t), len(g)) if censored else np.full(len(g), np.inf)
    event, time = (t <= c).astype(int), np.minimum(t, c)
    if tied: time = np.ceil(time * 5) / 5
    return X - X.mean(0), np.eye(groups)[g], time, event, g


def importance(sigma, X, Z, time, event, theta, curvature, draws=20000, seed=1):
    """The integral over u at the same b, by draws from a t distribution around the peak."""
    p, q, r = X.shape[1], Z.shape[1], np.random.default_rng(seed)
    root, df = np.linalg.cholesky(np.linalg.inv(curvature[p:, p:])), 8
    z = r.normal(size=(draws // 2, q)); z = np.vstack([z, -z])
    s = np.sqrt(df / r.chisquare(df, draws // 2)); s = np.r_[s, s]
    e = z * s[:, None]; u = theta[p:] + e @ root.T
    from scipy.special import gammaln
    logq = gammaln((df + q) / 2) - gammaln(df / 2) - q / 2 * np.log(df * np.pi) - np.log(np.diag(root)).sum() - (df + q) / 2 * np.log1p((e ** 2).sum(1) / df)
    eta = (X @ theta[:p])[None, :] + sigma * u @ Z.T
    # The partial likelihood of all draws together.
    top = eta.max(1, keepdims=True); w = np.exp(eta - top); value = np.zeros(draws)
    for t in np.unique(time[event == 1]):
        risk, tied = time >= t, (time == t) & (event == 1); d = tied.sum()
        a, b = w[:, risk].sum(1), w[:, tied].sum(1)
        value += (eta - top)[:, tied].sum(1) - sum(np.log(a - l / d * b) for l in range(d))
    logs = value - (u ** 2).sum(1) / 2 - q / 2 * np.log(2 * np.pi) - logq
    m = logs.max(); weights = np.exp(logs - m)
    return m + np.log(weights.mean()), weights.std() / weights.mean() / np.sqrt(draws)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "write":
        for name, tied in (("plain", False), ("tied", True)):
            X, Z, time, event, g = simulate(5, 25, 8, 0.7, tied)
            best = minimize_scalar(lambda s: -laplace(np.exp(s), X, Z, time, event), bounds=(-4, 1.5), method="bounded", options={"xatol": 1e-10})
            s = np.exp(best.x); theta, value, H = inner(s, X, Z, time, event)
            np.savetxt(f"{sys.argv[2]}/cox_{name}.csv", np.c_[g, X, time, event], delimiter=",", header="g,x1,x2,time,event", comments="", fmt="%.17g")
            se = np.sqrt(np.diag(np.linalg.inv(H)))[:2]
            np.savetxt(f"{sys.argv[2]}/cox_{name}_result.csv", np.r_[s, theta[:2], se, value, -best.fun, s * theta[2:]], fmt="%.17g")
        sys.exit()
    X, Z, time, event, g = simulate(1, 6, 7, 0.6, True)
    eta = 0.3 * np.sin(np.arange(len(g))); value, gr, he = partial(eta, time, event); step = 1e-5; worst = [0, 0]
    for i in range(len(g)):
        e = step * (np.arange(len(g)) == i); a, b = partial(eta + e, time, event), partial(eta - e, time, event)
        worst = [max(worst[0], abs((a[0] - b[0]) / 2 / step - gr[i])), max(worst[1], np.abs((a[1] - b[1]) / 2 / step - he[i]).max())]
    print(f"derivatives of the partial likelihood: gradient within {worst[0]:.1e}, Hessian within {worst[1]:.1e}")
    print("groups size events sigma^  at sigma: approximation - integral (error of the draws)   sigma^ by the integral")
    for groups, size, censored in ((10, 30, .3), (25, 8, .3), (50, 8, .3), (50, 3, .3), (50, 8, 3), (100, 2, .3)):
        for sigma in (0.5, 1.0):
            data = simulate(groups + size, groups, size, sigma, False, censored); d = data[:4]
            grid = np.arange(0.1, 1.9, 0.1); f = lambda s: -laplace(s, *d)
            best = minimize_scalar(f, bounds=(0.01, 2.5), method="bounded").x
            def exact(s):
                theta, _, H = inner(s, *d); return importance(s, *d, theta, H)
            s0 = max(best, 0.05); points = s0 * np.array([0.8, 0.9, 1, 1.1, 1.2]); e = [exact(s) for s in points]
            fit = np.polyfit(np.log(points), [v[0] for v in e], 3); fine = np.linspace(np.log(points[0]), np.log(points[-1]), 2001)
            print(f"{groups:5d} {size:4d} {int(d[3].sum()):6d} {best:7.3f}   {laplace(s0, *d) - e[2][0]:9.4f} ({e[2][1]:.4f})   {np.exp(fine[np.argmax(np.polyval(fit, fine))]):7.3f}", flush=True)
