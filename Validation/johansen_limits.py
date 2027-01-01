"""Simulates the 5% limits of Johansen's tests with a constant, to check the published ones that the app uses. Takes about a minute."""
import numpy as np

rng, steps, runs = np.random.default_rng(5), 400, 20_000
published = {1: (3.8415, 3.8415), 2: (15.4943, 14.2639), 3: (29.7961, 21.1314), 4: (47.8545, 27.5858), 5: (69.8189, 33.8777)}
for k, limits in published.items():
    trace, largest = [], []
    for _ in range(runs // 500):
        # Wandering series with a drift in one of them, and regressions with a constant.
        e = rng.normal(size=(500, steps, k))
        x = np.cumsum(e, axis=1) - e
        x[:, :, -1] += 1e3 * np.arange(steps)
        x -= x.mean(1, keepdims=True)
        x[:, :, :-1] -= x[:, :, -1:] * (np.einsum("rti,rt->ri", x[:, :, :-1], x[:, :, -1]) / np.einsum("rt,rt->r", x[:, :, -1], x[:, :, -1])[:, None])[:, None, :]
        e = e - e.mean(1, keepdims=True)
        a, b, c = (np.einsum("rti,rtj->rij", u, v) for u, v in ((e, x), (x, x), (e, e)))
        values = -steps * np.log(1 - np.clip(np.linalg.eigvals(np.linalg.solve(c, a) @ np.linalg.solve(b, a.transpose(0, 2, 1))).real, 0, 1))
        trace += list(values.sum(1))
        largest += list(values.max(1))
    print(f"{k} left: trace {np.quantile(trace, 0.95):.2f} (published {limits[0]:.2f}), largest {np.quantile(largest, 0.95):.2f} ({limits[1]:.2f})", flush=True)
