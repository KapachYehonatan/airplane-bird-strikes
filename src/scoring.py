"""Scores for count forecasts (CRPS, intervals, deviance) and the paired bootstrap used to compare models."""
import numpy as np
import pandas as pd
from scipy import stats


def score_pmf(pmf, y, level=0.95):
    """Score one predictive pmf against the observed count.

    Args:
        pmf: Predictive probabilities for counts 0..M (M >= y), summing to 1.
        y: Observed count.
        level: Central interval level.

    Returns:
        Dict with crps, the interval bounds (low, high), covered and the predictive mean.
    """
    cdf = np.cumsum(pmf)
    m = np.arange(len(pmf))
    low = int(np.searchsorted(cdf, (1 - level) / 2))
    high = int(np.searchsorted(cdf, 1 - (1 - level) / 2))
    return {"crps": float(np.sum((cdf - (m >= y)) ** 2)), "low": low, "high": high,
            "covered": low <= y <= high, "mean": float(np.sum(m * pmf))}


def poisson_pmf(mu, y):
    """Poisson predictive pmf over 0..M with M covering the upper tail and the observed count.

    Args:
        mu: Forecast mean (0 gives a point mass at 0).
        y: Observed count.

    Returns:
        Array of probabilities.
    """
    if mu == 0:
        pmf = np.zeros(y + 1)
        pmf[0] = 1.0
        return pmf
    upper = int(max(y, mu + 12 * np.sqrt(mu) + 20))
    return stats.poisson.pmf(np.arange(upper + 1), mu)


def poisson_deviance(y, mu):
    """Poisson unit deviance of a point forecast (infinite if mu = 0 and y > 0)."""
    if mu == 0:
        return 0.0 if y == 0 else np.inf
    return 2 * ((y * np.log(y / mu) if y > 0 else 0.0) - (y - mu))


def paired_bootstrap(model_scores, comparator_scores, n_folds, n_boot=10_000, seed=42):
    """Paired bootstrap over airports of the mean score difference (model - comparator).

    Args:
        model_scores: Series of each airport's score summed over the test years, indexed by airport.
        comparator_scores: The same for the comparator.
        n_folds: Number of test years, to report means per airport-year.
        n_boot: Number of bootstrap draws.
        seed: Random seed (the same seed gives the same airport draws for every comparison).

    Returns:
        Dict with the difference, its 95% percentile CI, the relative difference (%) with CI, and the two-sided p.
    """
    airports = np.sort(model_scores.index)
    model = model_scores.loc[airports].to_numpy()
    comparator = comparator_scores.loc[airports].to_numpy()
    draws = np.random.default_rng(seed).integers(0, len(airports), size=(n_boot, len(airports)))
    boot_model, boot_comp = model[draws].mean(1) / n_folds, comparator[draws].mean(1) / n_folds
    diff, rel = boot_model - boot_comp, boot_model / boot_comp - 1
    mean_model, mean_comp = model.mean() / n_folds, comparator.mean() / n_folds
    return {"diff": mean_model - mean_comp, "ci_low": np.percentile(diff, 2.5), "ci_high": np.percentile(diff, 97.5),
            "rel_pct": 100 * (mean_model / mean_comp - 1), "rel_low": 100 * np.percentile(rel, 2.5),
            "rel_high": 100 * np.percentile(rel, 97.5),
            "p": min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean()))}


def holm_adjust(p_values):
    """Holm-adjusted p-values (family-wise error control under any dependence)."""
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    adjusted = np.empty_like(p_values)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[i])
        adjusted[i] = min(1.0, running)
    return adjusted
