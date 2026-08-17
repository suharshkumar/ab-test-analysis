# A/B Test & Experimentation Analysis

A full readout of an online A/B experiment. Not just "is p < 0.05", but power,
variance reduction, multiple-testing control, and a ship decision that uses
practical significance alongside the statistical kind.

## The readout

`python analyze.py`:

```
PRIMARY METRIC — conversion
  control 9.79%  vs  treatment 11.28%
  absolute lift +1.49%  (relative +15.2%)
  z = 4.19,  p < 0.0001
  95% CI on lift: [+0.79%, +2.18%]
  DECISION: SHIP - significant and practically meaningful
```

![experiment](images/experiment.png)

## The parts beyond a t-test

**Power and sample size, decided before looking at any data.** To detect a +10%
relative lift at 80% power you need about 14,700 users per group. At n=15,000
this experiment has 95% power. Running underpowered and then peeking is how
teams end up shipping noise.

**CUPED variance reduction.** CUPED subtracts `theta*(pre_period - mean)` using a
pre-experiment covariate. Same users, still an unbiased estimate, but the
variance drops 67%:

```
REVENUE effect: +0.409 / user
std error:  raw 0.0774  ->  CUPED 0.0442
95% CI:     raw [+0.28, +0.58]  ->  CUPED [+0.32, +0.50]
```

That's roughly 3x the sample size for free, which is why Microsoft and Netflix
lean on it to run experiments faster.

**Multiple-testing correction.** Test enough secondary metrics and one comes back
"significant" by chance. Benjamini-Hochberg FDR control keeps the real effect
and drops the noise:

```
pages_visited    raw p=0.0000  adj p=0.0000  significant   (real)
session_minutes  raw p=0.6898  adj p=0.8146  -             (null)
support_tickets  raw p=0.8146  adj p=0.8146  -             (null)
```

**An actual decision rule.** `ship_decision()` needs statistical significance, a
confidence interval excluding zero, and a lift over a practical threshold. A
result can clear p < 0.05 and still be too small to be worth shipping.

## Run it

```bash
pip install -r requirements.txt
python analyze.py        # full readout and figure
pytest -q                # 7 tests
```

## Layout

```
abtest/experiment.py   simulated experiment with a documented true effect
abtest/stats.py        z-test, CI, power/sample size, CUPED, BH correction, ship rule
analyze.py             the readout and figures
tests/                 pytest
```
