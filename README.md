# A/B Test & Experimentation Analysis

A rigorous end-to-end readout of an online A/B experiment — not just "is p < 0.05?",
but **power, variance reduction, multiple-testing control, and an actual ship
decision** based on statistical *and* practical significance.

## The full readout (`python analyze.py`)

```
PRIMARY METRIC — conversion
  control 9.79%  vs  treatment 11.28%
  absolute lift +1.49%  (relative +15.2%)
  z = 4.19,  p < 0.0001
  95% CI on lift: [+0.79%, +2.18%]
  DECISION: SHIP - significant and practically meaningful
```

![experiment](images/experiment.png)

## What makes this more than a t-test

**1. Power & sample size — decided *before* peeking.**
To detect a +10% relative lift at 80% power you need **~14,700 users per group**; at
n=15,000 the experiment has **95% power**. Running underpowered is how teams ship noise.

**2. CUPED variance reduction.**
CUPED subtracts `theta·(pre_period − mean)` from the metric using a pre-experiment
covariate. Same users, unbiased estimate, but here **variance drops 67%**:

```
REVENUE effect: +0.409 / user
std error:  raw 0.0774  ->  CUPED 0.0442
95% CI:     raw [+0.28, +0.58]  ->  CUPED [+0.32, +0.50]
```

That's like getting ~3× the sample size for free — the technique Microsoft/Netflix
use to speed up experimentation.

**3. Multiple-testing correction.**
Test enough secondary metrics and one will look "significant" by chance. Benjamini-
Hochberg FDR control keeps the real effect and rejects the noise:

```
pages_visited    raw p=0.0000  adj p=0.0000  significant   (real)
session_minutes  raw p=0.6898  adj p=0.8146  -             (null)
support_tickets  raw p=0.8146  adj p=0.8146  -             (null)
```

**4. A decision rule.** `ship_decision()` requires statistical significance, a CI
that excludes zero, *and* a lift above a practical threshold — not just p < 0.05.

## Run it

```bash
pip install -r requirements.txt
python analyze.py        # full readout + figure
pytest -q                # 7 tests: z-test, power, CUPED, BH correction, decision logic
```

## Layout

```
abtest/experiment.py   simulated experiment with a documented true effect
abtest/stats.py        z-test, CI, power/sample-size, CUPED, BH correction, ship rule
analyze.py             the full readout + figures
tests/                 pytest
```

## Concepts demonstrated

Two-proportion z-test · confidence intervals · statistical power & sample sizing ·
CUPED variance reduction · Benjamini-Hochberg FDR · practical vs statistical
significance · why you can't peek at underpowered tests.
