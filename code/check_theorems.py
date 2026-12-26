"""Numerical and symbolic checks of the paper's statements. They support the proofs and do not replace them."""
import numpy as np
import sympy as sp
from scipy.integrate import quad


def changing_growth():
    """Theorem 1: growth identity, matched slope, and the error of a cohort dated 7 days too early (affine growth rates)."""
    a0, a1, b0, b1 = .09, -.004, .02, -.006
    C = lambda x: x ** 2 * np.exp(-x / 2)
    lnA, lnB = (lambda u: a0 * u + a1 * u * u / 2), (lambda u: b0 * u + b1 * u * u / 2)
    alpha, beta = (lambda u: a0 + a1 * u), (lambda u: b0 + b1 * u)
    integral = lambda g: quad(g, 0, 14, limit=200)[0]
    lnJ = lambda t: lnB(t) + np.log(integral(lambda x: np.exp(lnA(t - x)) * C(x)))
    for t in (0., 7., 20.):
        Z = integral(lambda x: np.exp(lnA(t - x)) * C(x))
        mean = integral(lambda x: x * np.exp(lnA(t - x)) * C(x)) / Z
        growth = (lnJ(t + 1e-4) - lnJ(t - 1e-4)) / 2e-4
        identity = beta(t) + integral(lambda x: alpha(t - x) * np.exp(lnA(t - x)) * C(x)) / Z
        slope = lambda s: alpha(t - mean) + beta(s + mean)
        assert abs(growth - identity) < 1e-6 and abs(growth - slope(t - mean)) < 1e-6
        assert abs(slope(t - mean - 7) - growth + 7 * b1) < 1e-6
    print("Theorem 1: identity, matching rule and mismatch error agree")


def views_fix_growth():
    """Theorem 2: alpha(u) + beta(v) recovered from normalised views alone, for irregular growth."""
    k, d = np.arange(15), np.arange(200)
    alpha, beta = .05 + .08 * np.sin(d / 11), .02 * np.cos(d / 7) - .0006 * (d - 100)
    lnA, lnB, C = np.cumsum(alpha), np.cumsum(beta), (k + .5) ** 1.6 * np.exp(-(k + .5) / 2.5)
    norm = lambda x: x / x.sum()
    f, b = (lambda s: norm(np.exp(lnB[s + k]) * C)), (lambda t: norm(np.exp(lnA[t - k]) * C))
    worst = 0
    for u in range(75, 120):
        for v in range(80, 120):
            tau = 5
            ratio = np.log(b(u + tau + 1) / f(v - tau))
            worst = max(worst, abs(-(ratio[tau + 1] - ratio[tau]) - (alpha[u + 1] + beta[v + 1])))
    assert worst < 1e-10
    print("Theorem 2: growth rates recovered from views without counts")


def one_list_gives_counts():
    """Proposition 3: row and column shares of one table rebuild its daily totals up to a constant."""
    n = np.triu(np.random.default_rng(0).poisson(6, (12, 12)) + 1.0)
    p, q = n / n.sum(1, keepdims=True), n / n.sum(0, keepdims=True)
    row, col = np.full(12, np.nan), np.full(12, np.nan)
    row[0] = 1
    for _ in range(24):
        for i, j in zip(*np.nonzero(n)):
            if np.isfinite(row[i]) and np.isnan(col[j]):
                col[j] = row[i] * p[i, j] / q[i, j]
            if np.isfinite(col[j]) and np.isnan(row[i]):
                row[i] = col[j] * q[i, j] / p[i, j]
    assert np.allclose(col / col[0], n.sum(0) / n.sum(0)[0])
    print("Proposition 3: one list's views rebuild its counts")


def product_law_error():
    """Theorem 5: leading error term of the four-number formula."""
    r, x, k2, k3, k4 = sp.symbols("r x k2 k3 k4", positive=True)
    v = k2 - k3 * x + k4 * x ** 2 / 2
    ratio = sp.integrate(v, (x, 0, r)) / (r * sp.sqrt(k2 * v.subs(x, r)))
    error = sp.series(ratio - 1, r, 0, 3).removeO()
    assert sp.simplify(error + r ** 2 * k2 / 24 * (2 * k4 / k2 ** 2 - 3 * k3 ** 2 / k2 ** 3)) == 0
    print("Theorem 5: error term agrees")


if __name__ == "__main__":
    changing_growth()
    views_fix_growth()
    one_list_gives_counts()
    product_law_error()
