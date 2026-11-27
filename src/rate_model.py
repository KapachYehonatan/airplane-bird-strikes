"""Strike-rate mixed model for airports and its goodness-of-fit metrics.

Strike-rate mixed model (negative binomial GLMM, fitted with PyMC):
    y_it ~ NegBin(mu_it, psi),  Var = mu + psi * mu^2
    log mu_it = log(n_it / 1e4) + alpha_i + delta * d_it + tau_t
    alpha_i ~ Normal(mu_alpha + gamma' x_i, sigma_u)     x_i = local share (z) + centred flyway indicators
    tau_t = tau_{t-1} + eps_t,  eps_t ~ Normal(0, sigma_tau),  tau_first = 0   (random walk, no drift)
y = strikes, n = operations, d = yearly change in air-carrier share (vs the airport's training mean, per SD).
Covariates were chosen by cross-validated selection (see results/analysis_log.md).
"""
import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
from scipy import stats

FLYWAYS = ["Pacific", "Central", "Mississippi"]  # Atlantic is the reference level (indicators are centred)
SEED = 42


def prepare_model_inputs(airport_year, locations, train_years):
    """Add model covariates, using only the training years to compute airport averages and scales.

    Args:
        airport_year: Airport-year table from src/airport_data.py (all years).
        locations: Airport locations with a "flyway" column, indexed by FAA ID.
        train_years: Years used to fit the model.

    Returns:
        panel: airport_year with ac_dev (standardized yearly air-carrier change) and airport_idx.
        airports: One row per airport with the airport-level covariates (local_z, centred flyway indicators).
    """
    panel = airport_year.copy()
    panel["air_carrier_share"] = panel["itinerant_air_carrier"] / panel["total_operations"]
    train = panel[panel["year"].isin(train_years)]

    local_share = train.groupby("locid")["local_total"].sum() / train.groupby("locid")["total_operations"].sum()
    airports = pd.DataFrame({"local_z": (local_share - local_share.mean()) / local_share.std()})
    for flyway in FLYWAYS:
        indicator = (locations.loc[airports.index, "flyway"] == flyway).astype(float)
        airports[f"flyway_{flyway}"] = indicator - indicator.mean()

    mean_share = train.groupby("locid")["air_carrier_share"].mean()
    deviation = panel["air_carrier_share"] - panel["locid"].map(mean_share)
    panel["ac_dev"] = deviation / deviation[panel["year"].isin(train_years)].std()
    panel["airport_idx"] = panel["locid"].map({locid: i for i, locid in enumerate(airports.index)})
    return panel, airports


def fit_model(panel, airports, train_years):
    """Fit the strike-rate mixed model on the training years.

    Args:
        panel: Output of prepare_model_inputs.
        airports: Output of prepare_model_inputs.
        train_years: Consecutive years to fit on.

    Returns:
        ArviZ InferenceData with the posterior.
    """
    train = panel[panel["year"].isin(train_years)]
    X = airports.values
    with pm.Model():
        mu_alpha = pm.Normal("mu_alpha", 0, 2.5)
        gamma = pm.Normal("gamma", 0, 1, shape=X.shape[1])
        sigma_u = pm.HalfNormal("sigma_u", 1.0)
        alpha = pm.Normal("alpha", mu_alpha + pm.math.dot(X, gamma), sigma_u, shape=len(airports))
        delta = pm.Normal("delta", 0, 1)
        psi = pm.HalfNormal("psi", 0.5)
        sigma_tau = pm.HalfNormal("sigma_tau", 0.2)
        steps = pm.Normal("steps", 0, sigma_tau, shape=len(train_years) - 1)
        tau = pm.Deterministic("tau", pm.math.concatenate([[0.0], pm.math.cumsum(steps)]))
        log_mu = (np.log(train["total_operations"].values / 1e4) + alpha[train["airport_idx"].values]
                  + delta * train["ac_dev"].values + tau[train["year"].values - train_years[0]])
        pm.NegativeBinomial("y", mu=pm.math.exp(log_mu), alpha=1 / psi, observed=train["strikes"].values)
        return pm.sample(1000, tune=1000, chains=4, cores=4, target_accept=0.9, random_seed=SEED,
                         progressbar=False)


def check_convergence(idata):
    """Unrounded max R-hat, min bulk ESS and divergences; passes if R-hat < 1.01, ESS > 400, no divergences."""
    names = ["mu_alpha", "gamma", "sigma_u", "alpha", "delta", "psi", "sigma_tau", "steps"]
    rhat = max(float(az.rhat(idata, var_names=[v])[v].max()) for v in names)
    ess = min(float(az.ess(idata, var_names=[v], method="bulk")[v].min()) for v in names)
    divergences = int(idata.sample_stats["diverging"].sum())
    return {"max_rhat": rhat, "min_ess_bulk": ess, "divergences": divergences,
            "passed": rhat < 1.01 and ess > 400 and divergences == 0}


def simulate_forecast(idata, future, last_train_year, interval=0.95):
    """Posterior predictive total strikes per airport over the future years in `future`.

    The national level continues as a random walk from the last training year; counts are simulated from the
    negative binomial. Returns the mean forecast and the central predictive interval per airport.
    """
    rng = np.random.default_rng(SEED)
    post = idata.posterior.stack(sample=("chain", "draw"))
    horizon = future["year"].max() - last_train_year
    steps = rng.normal(size=(horizon, post.sizes["sample"])) * post["sigma_tau"].values
    tau_future = post["tau"].values[-1, :] + np.cumsum(steps, axis=0)
    log_mu = (np.log(future["total_operations"].values / 1e4)[:, None]
              + post["alpha"].values[future["airport_idx"].values, :]
              + future["ac_dev"].values[:, None] * post["delta"].values
              + tau_future[future["year"].values - last_train_year - 1, :])
    mu = np.exp(log_mu)
    size = 1 / post["psi"].values
    sims = rng.negative_binomial(size, size / (size + mu))
    tail = (1 - interval) / 2
    totals = pd.DataFrame(sims, index=future["locid"].values).groupby(level=0).sum()
    return pd.DataFrame({
        "forecast": pd.DataFrame(mu, index=future["locid"].values).groupby(level=0).sum().mean(axis=1),
        "low": totals.quantile(tail, axis=1),
        "high": totals.quantile(1 - tail, axis=1),
    })


def poisson_deviance(observed, predicted):
    """Poisson deviance per unit (0 * log 0 = 0)."""
    observed, predicted = np.asarray(observed, float), np.asarray(predicted, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_term = np.where(observed > 0, observed * np.log(observed / predicted), 0.0)
    return 2 * (log_term - (observed - predicted))


def interval_score(observed, low, high, alpha=0.05):
    """Interval score of a central (1 - alpha) interval: width plus 2/alpha times the miss distance."""
    observed, low, high = (np.asarray(v, float) for v in (observed, low, high))
    return (high - low) + (2 / alpha) * ((low - observed) * (observed < low) + (observed - high) * (observed > high))


def paired_bootstrap(score_model, score_base, n_boot=10_000):
    """Paired bootstrap over units of the mean score difference (model - base).

    Returns:
        mean difference, 95% percentile CI (low, high), two-sided p-value.
    """
    diff = np.asarray(score_model, float) - np.asarray(score_base, float)
    resamples = np.random.default_rng(SEED).integers(0, len(diff), size=(n_boot, len(diff)))
    boot = diff[resamples].mean(axis=1)
    p_value = min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))
    return diff.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5), p_value


def holm_adjust(p_values):
    """Holm step-down adjusted p-values (family-wise error control, no dependence assumption)."""
    p_values = np.asarray(p_values, float)
    adjusted, running_max = np.empty(len(p_values)), 0.0
    for rank, i in enumerate(np.argsort(p_values)):
        running_max = max(running_max, min(1.0, (len(p_values) - rank) * p_values[i]))
        adjusted[i] = running_max
    return adjusted


def forecast_metrics(forecast, observed, baseline, operations):
    """Out-of-sample goodness of fit of airport totals.

    Args:
        forecast: Output of simulate_forecast.
        observed: Observed totals per airport.
        baseline: No-skill forecast per airport (national rate x operations), for R2_dev.
        operations: Total operations per airport over the same years.

    Returns:
        Dict of metrics.
    """
    forecast = forecast.reindex(observed.index)
    deviance = poisson_deviance(observed, forecast["forecast"])
    inside = (observed >= forecast["low"]) & (observed <= forecast["high"])
    return {
        "airports": len(observed),
        "mean_deviance": deviance.mean(),
        "r2_dev": 1 - deviance.sum() / poisson_deviance(observed, baseline.reindex(observed.index)).sum(),
        "spearman_rate": stats.spearmanr(forecast["forecast"] / operations, observed / operations).statistic,
        "calibration": observed.sum() / forecast["forecast"].sum(),
        "coverage_95": inside.mean(),
        "interval_score": interval_score(observed, forecast["low"], forecast["high"]).mean(),
    }


def airport_rates(idata, airports, reference_year_index=-1):
    """Posterior airport risk measures for the ranking.

    Returns per airport:
        rate_per_10k: strikes per 10,000 operations at the national level of the reference (last) year,
            at the airport's average air-carrier share, with a 95% credible interval;
        peer_rr: rate relative to the model's expectation for similar airports (same local share and flyway),
            exp(alpha_i - mu_alpha - gamma' x_i), with a 95% credible interval and P(peer_rr > 1).
    """
    post = idata.posterior.stack(sample=("chain", "draw"))
    alpha = post["alpha"].values
    log_rate = alpha + post["tau"].values[reference_year_index, :]
    peer_log_rr = alpha - post["mu_alpha"].values - airports.values @ post["gamma"].values
    rate, peer_rr = np.exp(log_rate), np.exp(peer_log_rr)
    return pd.DataFrame({
        "rate_per_10k": rate.mean(axis=1),
        "rate_low": np.quantile(rate, 0.025, axis=1), "rate_high": np.quantile(rate, 0.975, axis=1),
        "peer_rr": peer_rr.mean(axis=1),
        "peer_rr_low": np.quantile(peer_rr, 0.025, axis=1), "peer_rr_high": np.quantile(peer_rr, 0.975, axis=1),
        "prob_above_peers": (peer_log_rr > 0).mean(axis=1),
    }, index=airports.index)


def covariate_effects(idata, covariate_names):
    """Rate ratios (posterior mean and 95% credible interval) for the covariates and the yearly air-carrier change."""
    post = idata.posterior.stack(sample=("chain", "draw"))
    draws = np.vstack([np.exp(post["gamma"].values), np.exp(post["delta"].values)[None, :]])
    return pd.DataFrame({"rate_ratio": draws.mean(axis=1), "low": np.quantile(draws, 0.025, axis=1),
                         "high": np.quantile(draws, 0.975, axis=1)},
                        index=list(covariate_names) + ["air-carrier share change (per SD)"])
