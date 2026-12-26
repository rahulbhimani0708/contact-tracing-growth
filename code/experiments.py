"""Shared steps of the experiments: which days are usable, the measured growth, and one simulated outbreak from start to end."""
from multiprocessing import Pool
import numpy as np
import pandas as pd
from moving_mirror import moving_mirror, split_views
from simulate_outbreaks import outbreak
from steady_mirror import steady_mirror


def rmse(x):
    return float(np.sqrt((x ** 2).mean()))


def log_linear_growth(counts):
    """Slope of a Poisson log-linear trend in daily counts."""
    y = np.asarray(counts, float)
    x = np.arange(len(y)) - (len(y) - 1) / 2
    b = np.array([np.log(y.mean() + 1e-9), 0.0])
    for _ in range(60):
        mu = np.exp(np.clip(b[0] + b[1] * x, -30, 30))
        g = np.array([(y - mu).sum(), ((y - mu) * x).sum()])
        a, c, d = mu.sum(), (mu * x).sum(), (mu * x * x).sum()
        step = np.array([d * g[0] - c * g[1], a * g[1] - c * g[0]]) / (a * d - c * c + 1e-12)
        b += np.clip(step, -1, 1)
        if np.abs(step).max() < 1e-9:
            break
    return b[1]


def usable(F, B, T):
    """Pairs that the steady estimator uses on day T, and whether both views hold 30 pairs and 10 infectors."""
    f = (F[0] > T - 28) & (F[0] <= T - 14) & (F[1] <= T) & (F[1] - F[0] <= 14)
    b = (B[1] > T - 14) & (B[1] <= T) & (B[1] - B[0] <= 14)
    return f, b, min(f.sum(), b.sum()) >= 30 and min(len(set(F[2][f])), len(set(B[2][b]))) >= 10


def steady(F, B, f, b):
    return steady_mirror((F[1] - F[0])[f], (B[1] - B[0])[b], F[2][f], B[2][b])


def measured(reports, a, t, T):
    """Growth of linked cases over the last 14 and 28 days, and of all cases over the last 14."""
    ok = (t <= T) & (t - a <= 14)
    count = lambda x, n: np.bincount(x[(x > T - n) & (x <= T)] - T + n - 1, minlength=n)
    return dict(linked14=log_linear_growth(count(t[ok], 14)), linked28=log_linear_growth(count(t[ok], 28)), cases14=log_linear_growth(count(reports, 14)))


def one_outbreak(arg):
    seed, settings, controls = arg
    reports, a, t, fam = outbreak(seed)
    g = np.random.default_rng(10 ** 6 + seed)
    F, B = split_views(a, t, fam, g)
    if controls:  # inputs on which a sound method must do badly
        tF, tB = F[1] - F[0], B[1] - B[0]
        mix = g.permutation(np.r_[tF, tB])
        P1, P2 = (F[0], F[0] + mix[:len(tF)], F[2]), (B[1] - mix[len(tF):], B[1], B[2])
        halved = np.round(tB * np.where((B[1] // 10) % 2 == 0, .5, 1)).astype(int)
        H = (B[1] - halved, B[1], B[2])
    out = []
    for T in range(40 + seed % 14, 125, 14):
        f, b, ok = usable(F, B, T)
        if not ok:
            continue
        q = dict(seed=seed, T=T, n=min(f.sum(), b.sum()), **measured(reports, a, t, T))
        q["steady"], q["steady_se"] = steady(F, B, f, b)
        for i, s in enumerate(settings):
            q[f"new{i}"], q[f"new{i}_se"] = moving_mirror(F, B, T, **s)
        if controls:
            q["shuffled"] = moving_mirror(P1, P2, T, **settings[0])[0]
            q["halved"] = moving_mirror(F, H, T, **settings[0])[0]
        out.append(q)
    return out


def run_simulations(seeds, settings, controls=False, workers=4):
    with Pool(workers) as pool:
        rows = pool.imap_unordered(one_outbreak, [(s, settings, controls) for s in seeds], chunksize=4)
        return pd.DataFrame([r for x in rows for r in x]).sort_values(["seed", "T"], ignore_index=True)
