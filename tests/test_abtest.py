"""Tests for the experiment statistics."""

import numpy as np

from abtest.experiment import generate_experiment
from abtest.stats import (
    achieved_power, conversion_test, cuped, multiple_testing,
    required_sample_size, ship_decision,
)


def test_ztest_detects_real_difference():
    res = conversion_test(1000, 10000, 1200, 10000)   # 10% vs 12%
    assert res["significant"]
    assert res["abs_lift"] > 0
    assert res["ci"][0] > 0                            # CI excludes zero


def test_ztest_finds_nothing_when_equal():
    res = conversion_test(1000, 10000, 1010, 10000)   # ~no difference
    assert not res["significant"]


def test_sample_size_monotonic():
    # smaller detectable effect and higher power both require more users
    assert required_sample_size(0.10, 0.05) > required_sample_size(0.10, 0.20)
    assert required_sample_size(0.10, 0.10, power=0.9) > required_sample_size(0.10, 0.10, power=0.8)


def test_power_increases_with_n():
    assert achieved_power(0.10, 0.12, 20000) > achieved_power(0.10, 0.12, 2000)


def test_cuped_reduces_variance():
    df = generate_experiment(8000, seed=1)
    c, t = df[df.group == "control"], df[df.group == "treatment"]
    out = cuped(c.revenue.values, c.pre_revenue.values, t.revenue.values, t.pre_revenue.values)
    assert out["variance_reduction"] > 0.2             # strong pre-period correlation
    assert out["se_cuped"] < out["se_raw"]


def test_bh_correction_is_conservative():
    pvals = [0.001, 0.02, 0.04, 0.9]
    reject, p_adj = multiple_testing(pvals, alpha=0.05)
    assert all(pa >= p for pa, p in zip(p_adj, pvals))  # adjusted p-values never smaller
    assert reject[0]                                    # the strongest still survives


def test_ship_decision_logic():
    strong = conversion_test(1000, 10000, 1300, 10000)
    assert ship_decision(strong).startswith("SHIP")
    null = conversion_test(1000, 10000, 1005, 10000)
    assert ship_decision(null).startswith("DO NOT SHIP")
