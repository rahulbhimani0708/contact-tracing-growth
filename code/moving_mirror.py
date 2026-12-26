"""Growth from forward and backward contact-tracing intervals when growth itself is changing.

Model: expected linked pairs with infector dated s and infectee dated t are A(s) B(t) C(t - s), with any A, B and C.
Theorem 1: growth of linked cases is a mean of the growth rates of A and B, and a steady-growth reading is right to
first order when the forward cohort is dated one mean backward interval before the backward cohort.
Theorem 2: the normalised forward and backward views fix that growth on every day they cover, with no counts.
Estimator: ln A, ln B and ln C are free curves with smoothness priors, fitted to the two sets of views (each a
multinomial over the interval, cut off at today). Clusters are down-weighted by their design effects.

IMPORTANT (Proposition 3): the two views must come from different people. If one list supplies both, its views fix the
whole table of pairs, counts included, and the method only counts pairs in disguise. split_views() makes two separate
sets from one list: half the infectors for each, at most `cap` pairs a day.
"""
import numpy as np

def _slope_weights(k):
    x = np.arange(k) - (k - 1) / 2; return x / (x @ x)

def split_views(a, t, fam, rng, cap=30):
    """Two sets of pairs with no infector in common and at most `cap` pairs per infector day / infectee day."""
    u, f = np.unique(fam, return_inverse=True); half = rng.random(len(u)) < .5; order = rng.permutation(len(a))
    def take(m, day):
        o = order[m[order]]; o = o[np.argsort(day[o], kind="stable")]; first = np.r_[0, np.nonzero(np.diff(day[o]))[0] + 1] if len(o) else []
        rank = np.arange(len(o)) - np.repeat(first, np.diff(np.r_[first, len(o)]).astype(int)) if len(o) else np.array([], int); return o[rank < cap]
    F, B = take(half[f], a), take(~half[f], t); return (a[F], t[F], fam[F]), (a[B], t[B], fam[B])

def moving_mirror(forward, backward, T, W=14, w=14, sd_change=0.06, sd_day=0.4, sd_slope=0.3):
    """forward, backward: (infector day, infectee day, infector number) arrays from different people; T: today.
    Returns the growth of linked cases over the last w days, and its standard error."""
    S = W + w
    s0, k0 = [z.ravel() for z in np.meshgrid(np.arange(S), np.arange(W + 1), indexing="ij")]; c = s0 + k0 < S; s0, k0 = s0[c], k0[c]
    cell = -np.ones((S, W + 1), int); cell[s0, k0] = np.arange(len(s0)); inB = s0 + k0 >= W            # backward: last w days
    def tab(v, back):
        a, t, fam = v; keep = (t - a >= 0) & (t - a <= W) & (t <= T) & (a > T - S) & ((t > T - w) | (not back)); a, t, fam = a[keep] - (T - S + 1), t[keep] - (T - S + 1), fam[keep]
        m = np.unique(fam if back else fam * 1000 + t, return_counts=True)[1]     # design effect: shared infector / shared infector and day
        return np.bincount(cell[a, t - a], minlength=len(s0)).astype(float), (m ** 2).sum() / max(m.sum(), 1) if len(m) else 1.0
    (nF, dF), (nB, dB) = tab(forward, False), tab(backward, True); nB = nB[inB]
    p = 2 * S + W + 1; XF = np.zeros((len(s0), p)); XB = np.zeros((len(s0), p)); r = np.arange(len(s0))
    XF[r, S + s0 + k0] = 1; XF[r, 2 * S + k0] = 1; XB[r, s0] = 1; XB[r, 2 * S + k0] = 1; XB = XB[inB]
    gF, gB = s0, (s0 + k0)[inB] - W
    # priors for ln A, ln B: straight line + growth rate that is a random walk + independent daily noise; for ln C: line + random walk + noise
    u = np.arange(S) - (S - 1) / 2; L = np.tril(np.ones((S, S))); RW2 = L @ L
    K = sd_slope ** 2 * np.outer(u, u) + sd_change ** 2 * (RW2 @ RW2.T) + sd_day ** 2 * np.eye(S) + 1e-6
    v = np.arange(W + 1) - W / 2; Lc = np.tril(np.ones((W + 1, W + 1)))
    KC = sd_slope ** 2 * np.outer(v, v) + 0.7 ** 2 * (Lc @ Lc.T) + 0.1 ** 2 * np.eye(W + 1)
    P = np.zeros((p, p)); P[:S, :S] = P[S:2 * S, S:2 * S] = np.linalg.inv(K); P[2 * S:, 2 * S:] = np.linalg.inv(KC)
    th = np.zeros(p)
    def part(X, g, y, G, d, th):
        e = X @ th; mx = np.full(G, -np.inf); np.maximum.at(mx, g, e); q = np.exp(e - mx[g]); q /= np.bincount(g, q, G)[g]
        N = np.bincount(g, y, G); mu = N[g] * q; R = np.zeros((G, X.shape[1])); np.add.at(R, g, q[:, None] * X)
        ll = (y * np.log(q + 1e-300)).sum(); return ll / d, X.T @ (y - mu) / d, ((X * mu[:, None]).T @ X - (R * N[:, None]).T @ R) / d
    def total(th):
        A = part(XF, gF, nF, S, dF, th); B = part(XB, gB, nB, w, dB, th)
        return A[0] + B[0] - th @ P @ th / 2, A[1] + B[1] - P @ th, A[2] + B[2] + P
    f, g, H = total(th)
    for _ in range(50):
        step = np.linalg.solve(H, g); z = 1.0
        while True:
            f2, g2, H2 = total(th + z * step)
            if f2 >= f - 1e-9 or z < 1e-4: break
            z /= 2
        th = th + z * step; done = abs(f2 - f) < 1e-7; f, g, H = f2, g2, H2
        if done: break
    lA, lB, lC = th[:S], th[S:2 * S], th[2 * S:]; k = np.arange(W + 1); sw = _slope_weights(w); val = 0.0; D = np.zeros(p)
    for i, d in enumerate(range(S - w, S)):
        e = lA[d - k] + lC; m = e.max(); q = np.exp(e - m); val += sw[i] * (lB[d] + m + np.log(q.sum())); q /= q.sum()
        D[S + d] += sw[i]; D[d - k] += sw[i] * q; D[2 * S + k] += sw[i] * q
    return val, float(np.sqrt(D @ np.linalg.solve(H, D)))
