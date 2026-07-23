"""Full A/B experiment readout: significance, power, CUPED, multiple testing, decision.

Run: `python analyze.py`  (prints the readout, writes figures to images/)
"""

from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats as sps

from abtest.experiment import generate_experiment
from abtest.stats import (
    achieved_power, conversion_test, cuped, multiple_testing,
    required_sample_size, ship_decision,
)

IMG = os.path.join(os.path.dirname(__file__), "images")


def main():
    os.makedirs(IMG, exist_ok=True)
    df = generate_experiment(15000)
    ctrl = df[df.group == "control"]
    treat = df[df.group == "treatment"]

    # --- Primary metric: conversion -----------------------------------------
    res = conversion_test(ctrl.converted.sum(), len(ctrl), treat.converted.sum(), len(treat))
    print("PRIMARY METRIC — conversion")
    print(f"  control {res['p_ctrl']:.3%}  vs  treatment {res['p_treat']:.3%}")
    print(f"  absolute lift {res['abs_lift']:+.3%}  (relative {res['rel_lift']:+.1%})")
    print(f"  z = {res['z']:.2f},  p = {res['p_value']:.4f}")
    print(f"  95% CI on lift: [{res['ci'][0]:+.3%}, {res['ci'][1]:+.3%}]")
    print(f"  DECISION: {ship_decision(res)}\n")

    # --- Power / sample size ------------------------------------------------
    n_needed = required_sample_size(baseline=0.10, mde_rel=0.10)
    power = achieved_power(0.10, res["p_treat"], len(treat))
    print("POWER")
    print(f"  to detect a +10% relative lift at 80% power: {n_needed:,} users/group needed")
    print(f"  achieved power at n={len(treat):,}: {power:.1%}\n")

    # --- CUPED variance reduction on revenue --------------------------------
    cu = cuped(ctrl.revenue.values, ctrl.pre_revenue.values,
               treat.revenue.values, treat.pre_revenue.values)
    print("REVENUE — CUPED variance reduction")
    print(f"  effect estimate: {cu['effect']:+.3f} per user")
    print(f"  std error: raw {cu['se_raw']:.4f} -> CUPED {cu['se_cuped']:.4f}")
    print(f"  variance reduced by {cu['variance_reduction']:.1%} (same users!)")
    print(f"  95% CI: raw [{cu['ci_raw'][0]:+.2f}, {cu['ci_raw'][1]:+.2f}]"
          f" -> CUPED [{cu['ci_cuped'][0]:+.2f}, {cu['ci_cuped'][1]:+.2f}]\n")

    # --- Secondary metrics with multiple-testing correction -----------------
    metrics = ["pages_visited", "session_minutes", "support_tickets"]
    pvals = [sps.ttest_ind(treat[m], ctrl[m]).pvalue for m in metrics]
    reject, p_adj = multiple_testing(pvals, alpha=0.05)
    print("SECONDARY METRICS (Benjamini-Hochberg FDR control)")
    for m, p, pa, r in zip(metrics, pvals, p_adj, reject):
        print(f"  {m:16s} raw p={p:.4f}  adj p={pa:.4f}  {'significant' if r else '-'}")

    # --- Figures ------------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    rates = [res["p_ctrl"], res["p_treat"]]
    errs = [sps.norm.ppf(0.975) * np.sqrt(p * (1 - p) / len(ctrl)) for p in rates]
    ax[0].bar(["control", "treatment"], rates, yerr=errs, capsize=6, color=["#7f8c8d", "#27ae60"])
    ax[0].set_title("Conversion rate (95% CI)"); ax[0].set_ylabel("rate")

    ns = np.arange(2000, 40000, 1000)
    powers = [achieved_power(0.10, 0.11, int(n)) for n in ns]
    ax[1].plot(ns, powers); ax[1].axhline(0.8, ls="--", color="r", alpha=0.6)
    ax[1].set_title("Power vs sample size (to detect +10%)")
    ax[1].set_xlabel("users per group"); ax[1].set_ylabel("power")
    fig.tight_layout(); fig.savefig(f"{IMG}/experiment.png", dpi=110); plt.close(fig)
    print("\nFigure written to images/experiment.png.")


if __name__ == "__main__":
    main()
