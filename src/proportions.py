"""Shares per group with confidence intervals."""
import pandas as pd
from statsmodels.stats.proportion import proportion_confint


def share_with_ci(df, group_col, success_col, alpha=0.05):
    """Share of rows where success_col is True, per group, with Wilson confidence intervals.

    Wilson intervals keep good coverage for small groups and shares near 0 or 1,
    where the normal-approximation (Wald) interval does not.

    Args:
        df: Dataframe with one row per report.
        group_col: Column to group by.
        success_col: Boolean column; True counts as a success.
        alpha: 1 - confidence level.

    Returns:
        Dataframe indexed by group with n, n_success, share, ci_low, ci_high.
    """
    summary = df.groupby(group_col, observed=True)[success_col].agg(n="size", n_success="sum")
    summary["share"] = summary["n_success"] / summary["n"]
    ci_low, ci_high = proportion_confint(summary["n_success"], summary["n"], alpha=alpha, method="wilson")
    summary["ci_low"] = ci_low
    summary["ci_high"] = ci_high
    return summary
