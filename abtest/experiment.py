"""Simulate an online A/B experiment with a genuine (documented) treatment effect.

The treatment lifts conversion from 10.0% to ~11.2% and adds a little revenue. Each
user also has a PRE-experiment revenue covariate correlated with their in-experiment
revenue — that's what CUPED exploits to shrink variance. Several secondary metrics
(some real, some null) exist to demonstrate multiple-testing correction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def generate_experiment(n_per_group: int = 15000, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frames = []

    for group, conv_rate, rev_bump in [("control", 0.100, 0.0), ("treatment", 0.112, 0.40)]:
        n = n_per_group
        converted = rng.random(n) < conv_rate

        # Pre-experiment revenue (a stable user trait) and in-experiment revenue,
        # strongly correlated so CUPED has something to remove.
        pre_rev = rng.gamma(shape=2.0, scale=5.0, size=n)
        revenue = 0.8 * pre_rev + rng.normal(0, 4, n) + rev_bump + converted * 3.0
        revenue = np.clip(revenue, 0, None)

        frames.append(pd.DataFrame({
            "group": group,
            "converted": converted.astype(int),
            "revenue": revenue,
            "pre_revenue": pre_rev,
            # secondary metrics: one real effect (pages), the rest are null
            "pages_visited": rng.poisson(4 + (0.5 if group == "treatment" else 0.0), n),
            "session_minutes": rng.normal(6, 2, n),
            "support_tickets": rng.poisson(0.2, n),
        }))

    return pd.concat(frames, ignore_index=True)
