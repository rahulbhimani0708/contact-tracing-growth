# Epidemic growth from contact-tracing intervals

Code and results for the preprint *Reading a changing epidemic growth rate from forward and backward contact-tracing intervals, without case counts* (Rahul Bhimani, 2026). The preprint is not peer reviewed.

The time between an infector and the person they infected looks different when followed forward from infectors and backward from infected people. That difference holds the epidemic's growth rate, even while the rate is changing. This repository has the estimator, the simulations, the tests on three real outbreaks and checks of the theorems.

**This is research code, not a surveillance tool.** It worked in simulation. On real data it beat a guess of "no growth" in only one of three outbreaks.

## Results

Root-mean-square error per day, against measured growth of linked cases over the last 14 days:

| Test | New estimator | Steady-growth estimator | Guess no growth | 95% intervals held | Met both rules |
|---|---|---|---|---|---|
| Simulated outbreaks, not used for tuning | 0.040 | 0.077 | 0.090 | 96% | yes |
| India without Karnataka, 2020 (only fresh real test) | 0.160 | 0.227 | 0.093 | 97% | no |
| Karnataka, 2020 | 0.072 | 0.093 | 0.071 | 99% | no |
| Hong Kong, first wave, 2020 | 0.102 | 0.122 | 0.129 | 98% | yes |

The two rules were fixed before the test: a smaller error than both other columns, and 95% intervals that hold the measured value on at least 85% of days. Why the estimator failed on the India list is not known.

## Run it

You need Python 3.10 to 3.13. The whole run takes a few minutes and downloads about 13 MB of public data.

```
pip install -r requirements.txt
cd code
python check_theorems.py
python tune_settings.py
python run_tests.py
python make_figure.py
```

Random seeds are fixed, so with the versions in `requirements.txt` the files in `results/` should come out the same.

## Use the estimator

```python
from moving_mirror import moving_mirror, split_views

# a, t: whole-number days of infector and infectee; infector: a number for each infector; today: the current day
forward, backward = split_views(a, t, infector, rng)   # rng = numpy.random.default_rng(0)
growth, standard_error = moving_mirror(forward, backward, today)
```

The forward and backward sets must come from different people. If one list supplies both, the method only counts pairs in disguise (Proposition 3 of the preprint). `split_views` separates a single list for you.

## Files

| File | What it does |
|---|---|
| `code/moving_mirror.py` | The new estimator, for changing growth |
| `code/steady_mirror.py` | The steady-growth estimator and the four-number formula |
| `code/simulate_outbreaks.py` | Person-by-person simulated outbreaks with sudden changes |
| `code/outbreak_data.py` | Downloads and reads the public case lists |
| `code/experiments.py` | Steps shared by the experiments |
| `code/tune_settings.py` | Chooses the two smoothness settings on practice outbreaks |
| `code/run_tests.py` | The final test, with its rules written at the top |
| `code/make_figure.py` | Table 2 and Figure 2 |
| `code/check_theorems.py` | Checks Theorems 1, 2 and 5 and Proposition 3 |
| `results/` | Output of the runs: daily growth readings and summaries |

## Data

The case lists are not copied here. They are downloaded into `data/`, which git ignores, and compared with the fingerprints of the files used in the preprint.

- Karnataka: [CovidToday/covid19-karnataka](https://github.com/CovidToday/covid19-karnataka), described in [Gupta et al. 2022](https://doi.org/10.1371/journal.pone.0270789)
- Hong Kong: [dcadam/covid-19-sse](https://github.com/dcadam/covid-19-sse), described in [Adam et al. 2020](https://doi.org/10.1038/s41591-020-1092-0)
- India: [covid19india/api](https://github.com/covid19india/api), a volunteer-run list whose links are marked as suspected

Each list stays under its own source's terms.

## Use of AI

The theorems, proofs, code, analyses and first draft of the preprint were produced with Claude (Anthropic) at the author's direction.

## Licence

The code is under the MIT licence; see `LICENSE`.
