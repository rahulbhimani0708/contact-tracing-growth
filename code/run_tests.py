"""Step 2. The final test, with the settings frozen.

Rules fixed before the test was run
- Views: two sets of people with no infector in common, at most 30 pairs a day each.
- Target: measured growth of linked cases over the last 14 days. Days are the days cases became known.
- Usable day: 30 pairs and 10 infectors in each view.
- Pass: (1) smaller error than the steady estimator and than always guessing zero, and
        (2) the 95% interval holds the target on at least 85% of days.
- Fresh data: simulated outbreaks 5000-5299 and the India list without Karnataka. Karnataka and Hong Kong had been
  analysed with the steady estimator before the new one existed.
- Real lists are split 20 times at random; errors are averaged over splits, never the readings.

Noted after the test: on the real lists the cap of 30 was seldom reached (0% of dates in India, 23% in Karnataka, 1% in
Hong Kong), so daily pair numbers there still varied with growth. The estimator uses daily totals only as weights.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import outbreak_data as data
from experiments import measured, rmse, run_simulations, steady, usable
from moving_mirror import moving_mirror, split_views

RESULTS = Path(__file__).resolve().parent.parent / "results"


def real(name, date, links, last=None, splits=20):
    d0 = date.min()
    day = (date - d0).dt.days
    a, t = (pd.Series(links[:, j]).map(day).to_numpy(float) for j in (0, 1))
    ok = np.isfinite(a) & np.isfinite(t)
    fam = pd.factorize(links[ok, 0])[0]
    a, t = a[ok].astype(int), t[ok].astype(int)
    keep = t >= a
    a, t, fam = a[keep], t[keep], fam[keep]
    out = []
    for z in range(splits):
        F, B = split_views(a, t, fam, np.random.default_rng(z))
        for T in range(27, (last or t.max()) + 1):
            f, b, enough = usable(F, B, T)
            if enough:
                q = dict(outbreak=name, split=z, day=(d0 + pd.Timedelta(days=T)).date(), n=min(f.sum(), b.sum()), **measured(day.to_numpy(), a, t, T))
                q["steady"], q["steady_se"] = steady(F, B, f, b)
                q["new"], q["new_se"] = moving_mirror(F, B, T)
                out.append(q)
    print(name, "| cases", len(date), "| usable links", len(a), "| split-days", len(out))
    return pd.DataFrame(out)


def score(D, name):
    e = D.new - D.linked14
    return dict(test=name, windows=len(D), median_pairs=D.n.median(), rmse_new=rmse(e), rmse_steady=rmse(D.steady - D.linked14), rmse_zero=rmse(D.linked14),
                coverage_new=(e.abs() < 1.96 * D.new_se).mean(), rmse_steady_own_28_days=rmse(D.steady - D.linked28), rmse_zero_28_days=rmse(D.linked28),
                coverage_steady_own_28_days=((D.steady - D.linked28).abs() < 1.96 * D.steady_se).mean())


if __name__ == "__main__":
    S = run_simulations(range(5000, 5300), [{}], controls=True).rename(columns={"new0": "new", "new0_se": "new_se"})
    S.round(5).to_csv(RESULTS / "simulated_outbreaks.csv", index=False)
    rows = [dict(**score(S, "Simulated, new outbreaks"), rmse_control_shuffled=rmse(S.shuffled - S.linked14), rmse_control_halved=rmse(S.halved - S.linked14))]
    g, seeds = np.random.default_rng(1), S.seed.unique()
    by = dict(list(S.groupby("seed")))
    boot = [(rmse(x.new - x.linked14), rmse(x.steady - x.linked14)) for x in (pd.concat([by[i] for i in g.choice(seeds, len(seeds))]) for _ in range(500))]
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    print(f"{len(S)} evaluation days in {len(seeds)} outbreaks; 95% interval of the error: new {lo[0]:.3f} to {hi[0]:.3f}, steady {lo[1]:.3f} to {hi[1]:.3f}")
    kd, kl = data.karnataka()
    R = [real("India without Karnataka", *data.india_without_karnataka()),
         real("Karnataka", kd, kl, last=int((pd.Timestamp("2020-07-12") - kd.min()).days)),  # links stop being listed after 12 July
         real("Hong Kong, first wave", *data.hong_kong())]
    pd.concat(R).round(5).to_csv(RESULTS / "real_outbreaks.csv", index=False)
    summary = pd.DataFrame(rows + [score(x, x.outbreak.iloc[0]) for x in R]).round(4)
    summary.to_csv(RESULTS / "summary.csv", index=False)
    print(summary.set_index("test").T.to_string())
