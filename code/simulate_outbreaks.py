"""Outbreaks that change speed suddenly, with changing contact tracing. Built person by person; uses no mirror formula."""
import numpy as np
def outbreak(seed, days=130, cap=60000):
    g = np.random.default_rng(seed); R = np.empty(days + 60); p = np.empty(days + 60); d = 0
    while d < len(R): n = g.integers(8, 28); R[d:d + n] = g.uniform(.6, 2.0); d += n
    d = 0
    while d < len(p): n = g.integers(8, 28); p[d:d + n] = g.uniform(.1, .9); d += n
    inf = [np.sort(g.integers(0, days, 60)), ]; par = [np.full(60, -1)]; new = inf[0]; ids = np.arange(60); tot = 60
    while len(new) and tot < cap:
        nu = g.gamma(.35, 1 / .35, len(new)); m = np.clip(g.poisson(nu * 2.0), 0, 200)            # candidate infections, thinned by R(day)/2
        P = np.repeat(ids, m); day = np.repeat(new, m) + g.gamma(3.2, 1.7, m.sum()); ok = day < days; P, day = P[ok], day[ok]
        ok = g.random(len(day)) < R[day.astype(int)] / 2.0; P, day = P[ok], day[ok]
        ids = tot + np.arange(len(day)); inf.append(day); par.append(P); tot += len(day); new = day
    inf = np.concatenate(inf); par = np.concatenate(par); rep = np.floor(inf + g.gamma(4, 1.6, len(inf))).astype(int)
    late = np.isin(rep % 7, (5, 6)) & (g.random(len(rep)) < .4); rep = rep + late * (7 - rep % 7)                  # weekend reports slip to Monday
    c = np.nonzero(par >= 0)[0]; c = c[g.random(len(c)) < p[np.minimum(rep[c], len(p) - 1)]]; c = c[rep[par[c]] <= rep[c]]
    return rep, rep[par[c]], rep[c], par[c]
