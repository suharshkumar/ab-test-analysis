"""The statistics behind a trustworthy experiment readout."""

from __future__ import annotations

import numpy as np
from scipy import stats as sps
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize, proportions_ztest
from statsmodels.stats.multitest import multipletests


def conversion_test(x_ctrl, n_ctrl, x_treat, n_treat, alpha: float = 0.05):
    """Two-proportion z-test plus a confidence interval for the absolute lift."""
    p_ctrl, p_treat = x_ctrl / n_ctrl, x_treat / n_treat
    z, p_value = proportions_ztest([x_treat, x_ctrl], [n_treat, n_ctrl])

    se = np.sqrt(p_ctrl * (1 - p_ctrl) / n_ctrl + p_treat * (1 - p_treat) / n_treat)
    zc = sps.norm.ppf(1 - alpha / 2)
    diff = p_treat - p_ctrl
    return {
        "p_ctrl": p_ctrl,
        "p_treat": p_treat,
        "abs_lift": diff,
        "rel_lift": diff / p_ctrl,
        "z": float(z),
        "p_value": float(p_value),
        "ci": (diff - zc * se, diff + zc * se),
        "significant": p_value < alpha,
    }


def required_sample_size(baseline: float, mde_rel: float, alpha: float = 0.05, power: float = 0.8):
    """Users PER GROUP needed to detect a relative lift `mde_rel` at the given power."""
    effect = proportion_effectsize(baseline * (1 + mde_rel), baseline)
    n = NormalIndPower().solve_power(effect_size=effect, alpha=alpha, power=power, alternative="two-sided")
    return int(np.ceil(n))


def achieved_power(baseline: float, treat_rate: float, n_per_group: int, alpha: float = 0.05):
    effect = proportion_effectsize(treat_rate, baseline)
    return float(NormalIndPower().solve_power(effect_size=effect, nobs1=n_per_group, alpha=alpha,
                                              alternative="two-sided"))


def _mean_diff_ci(a, b, alpha=0.05):
    a, b = np.asarray(a), np.asarray(b)
    diff = b.mean() - a.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    zc = sps.norm.ppf(1 - alpha / 2)
    return diff, se, (diff - zc * se, diff + zc * se)


def cuped(y_ctrl, x_ctrl, y_treat, x_treat, alpha: float = 0.05):
    """CUPED variance reduction: subtract theta*(pre - mean_pre) from the metric.

    theta = cov(pre, y)/var(pre) is estimated on the pooled data. The adjusted
    metric is unbiased but has variance scaled by (1 - corr^2), so the confidence
    interval on the treatment effect shrinks with no extra users.
    """
    y = np.concatenate([y_ctrl, y_treat])
    x = np.concatenate([x_ctrl, x_treat])
    theta = np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1)
    x_mean = x.mean()

    yc_ctrl = np.asarray(y_ctrl) - theta * (np.asarray(x_ctrl) - x_mean)
    yc_treat = np.asarray(y_treat) - theta * (np.asarray(x_treat) - x_mean)

    _, se_raw, ci_raw = _mean_diff_ci(y_ctrl, y_treat, alpha)
    diff_c, se_cuped, ci_cuped = _mean_diff_ci(yc_ctrl, yc_treat, alpha)
    return {
        "theta": float(theta),
        "effect": float(diff_c),
        "se_raw": float(se_raw),
        "se_cuped": float(se_cuped),
        "variance_reduction": 1 - (se_cuped ** 2) / (se_raw ** 2),
        "ci_raw": ci_raw,
        "ci_cuped": ci_cuped,
    }


def multiple_testing(pvalues, alpha: float = 0.05):
    """Benjamini-Hochberg FDR correction across several metrics."""
    reject, p_adj, _, _ = multipletests(pvalues, alpha=alpha, method="fdr_bh")
    return list(reject), list(p_adj)


def ship_decision(result: dict, min_practical_rel_lift: float = 0.02) -> str:
    """Statistical AND practical significance -> a recommendation."""
    if not result["significant"]:
        return "DO NOT SHIP - difference not statistically significant"
    if result["rel_lift"] < min_practical_rel_lift:
        return "HOLD - statistically significant but below the practical threshold"
    if result["ci"][0] <= 0:
        return "HOLD - CI includes zero; collect more data"
    return "SHIP - significant and practically meaningful"
