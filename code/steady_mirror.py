"""Steady growth: the known exponential tilt between forward and backward intervals (paper, Section 5)."""
import numpy as np


def product_law(mean_f, sd_f, mean_b, sd_b):
    """Growth rate from four summary numbers (Theorem 5). Exact for Gaussian and (shifted, reflected) gamma intervals."""
    return (mean_f - mean_b) / (sd_f * sd_b)


def steady_mirror(forward, backward, cluster_f=None, cluster_b=None):
    """Logistic regression of direction on interval length. Returns the growth rate and its cluster-robust standard error.

    forward, backward: interval lengths in days. cluster_f, cluster_b: infector number of each interval.
    """
    f, b = np.asarray(forward, float), np.asarray(backward, float)
    x, y = np.r_[f, b], np.r_[np.zeros(len(f)), np.ones(len(b))]
    if cluster_f is None or cluster_b is None:
        cl = np.arange(len(x))
    else:
        cl = np.unique(np.r_[np.asarray(cluster_f), np.asarray(cluster_b)], return_inverse=True)[1]
    X, beta = np.c_[np.ones(len(x)), x], np.zeros(2)
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ beta))
        H = (X * (p * (1 - p))[:, None]).T @ X
        step = np.linalg.solve(H, X.T @ (y - p))
        beta += step
        if np.abs(step).max() < 1e-10:
            break
    p = 1 / (1 + np.exp(-X @ beta))
    G = np.zeros((cl.max() + 1, 2))
    np.add.at(G, cl, X * (y - p)[:, None])
    V = np.linalg.solve(H, G.T @ G) @ np.linalg.inv(H)
    return -beta[1], float(np.sqrt(V[1, 1]))
