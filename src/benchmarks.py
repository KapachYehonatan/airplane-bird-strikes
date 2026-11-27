"""Benchmark forecasters for the strike-rate mixed model: naive last-year rate (N) and a global LightGBM model (G).

Both forecast an airport's strikes `horizon` years after the forecast origin, given that year's operations.
Their 95% intervals come from split conformal prediction on scaled residuals r = (y - yhat) / sqrt(yhat + 1),
computed on forecasts the model did not train on.
"""
import math

import lightgbm as lgb
import numpy as np
import pandas as pd

SEED = 42
ALPHA = 0.05
LGBM_FEATURES = ["rate_t", "rate_t_minus_1", "rate_mean", "local_z", "flyway", "ac_dev_target", "log_ops_t"]
LGBM_PARAMS = {"objective": "poisson", "seed": SEED, "deterministic": True, "verbose": -1}  # defaults otherwise
FLYWAY_LEVELS = ["Pacific", "Central", "Mississippi", "Atlantic"]


def scaled_residual(observed, forecast):
    """Forecast error scaled by sqrt(forecast + 1), so small and large airports share one scale."""
    return (observed - forecast) / np.sqrt(forecast + 1)


def conformal_interval(forecast, residuals, alpha=ALPHA):
    """Split-conformal (1 - alpha) interval from held-out scaled residuals, with the (n+1) correction.

    Args:
        forecast: Point forecasts (array).
        residuals: Scaled residuals of forecasts the model did not train on.
        alpha: Miss rate of the interval.

    Returns:
        low, high arrays (low floored at 0).
    """
    n = len(residuals)
    q_low = np.quantile(residuals, math.floor((n + 1) * alpha / 2) / n, method="lower")
    q_high = np.quantile(residuals, min(1.0, math.ceil((n + 1) * (1 - alpha / 2)) / n), method="higher")
    scale = np.sqrt(forecast + 1)
    return np.maximum(0, forecast + q_low * scale), forecast + q_high * scale


def naive_forecast(panel, origin, horizon=1):
    """Naive benchmark: the airport's rate in the origin year x operations in the target year.

    Conformal residuals come from the same rule applied at earlier origins (target years up to `origin`).

    Args:
        panel: Airport-year table with locid, year, strikes, total_operations.
        origin: Last year of data used.
        horizon: Years ahead to forecast.

    Returns:
        Dataframe indexed by locid with forecast, low, high.
    """
    strikes = panel.pivot(index="locid", columns="year", values="strikes")
    operations = panel.pivot(index="locid", columns="year", values="total_operations")

    def rule(t):
        return strikes[t] / operations[t] * operations[t + horizon]

    first_year = strikes.columns.min()
    residuals = np.concatenate([scaled_residual(strikes[t + horizon], rule(t)).values
                                for t in range(first_year, origin - horizon + 1)])
    forecast = rule(origin).astype(float)
    low, high = conformal_interval(forecast.values, residuals)
    return pd.DataFrame({"forecast": forecast, "low": low, "high": high})


def lightgbm_rows(panel, airports, locations, origins, horizon):
    """One row per airport and origin t: features known at t, target y_{t+h} and offset log n_{t+h}.

    Rates are strikes per 10,000 operations. local_z and ac_dev come from prepare_model_inputs.
    """
    strikes = panel.pivot(index="locid", columns="year", values="strikes")
    operations = panel.pivot(index="locid", columns="year", values="total_operations")
    ac_dev = panel.pivot(index="locid", columns="year", values="ac_dev")
    first_year = strikes.columns.min()
    rows = []
    for t in origins:
        history = list(range(first_year, t + 1))
        rows.append(pd.DataFrame({
            "locid": strikes.index,
            "rate_t": strikes[t] / operations[t] * 1e4,
            "rate_t_minus_1": strikes[t - 1] / operations[t - 1] * 1e4 if t > first_year else np.nan,
            "rate_mean": strikes[history].sum(axis=1) / operations[history].sum(axis=1) * 1e4,
            "local_z": airports["local_z"].reindex(strikes.index).values,
            "flyway": locations["flyway"].reindex(strikes.index).values,
            "ac_dev_target": ac_dev[t + horizon],
            "log_ops_t": np.log(operations[t]),
            "y": strikes[t + horizon],
            "offset": np.log(operations[t + horizon]),
        }))
    rows = pd.concat(rows, ignore_index=True)
    rows["flyway"] = pd.Categorical(rows["flyway"], categories=FLYWAY_LEVELS)
    return rows


def fit_predict_lightgbm(train, predict):
    """Fit LightGBM (Poisson loss, log-operations offset, 100 rounds) and return predicted counts and the model.

    LightGBM starts from 0 when an offset is given, so the training log-rate is added to the offset
    (what its boost_from_average does without an offset).
    """
    base = np.log(train["y"].sum() / np.exp(train["offset"]).sum())
    data = lgb.Dataset(train[LGBM_FEATURES], train["y"], init_score=train["offset"] + base)
    booster = lgb.train(LGBM_PARAMS, data, num_boost_round=100)
    raw = booster.predict(predict[LGBM_FEATURES], raw_score=True)
    return np.exp(raw + predict["offset"].values + base), booster


def lightgbm_forecast(panel, airports, locations, origin, horizon=1):
    """Global LightGBM benchmark with conformal intervals from 5-fold out-of-fold predictions (split by airport).

    Args:
        panel: Output of prepare_model_inputs (training years up to `origin`).
        airports: Output of prepare_model_inputs.
        locations: Airport locations with a "flyway" column.
        origin: Last year of data used.
        horizon: Years ahead to forecast.

    Returns:
        forecast: Dataframe indexed by locid with forecast, low, high.
        gain_share: Each feature's share of total split gain in the final model.
    """
    first_year = panel["year"].min()
    train = lightgbm_rows(panel, airports, locations, range(first_year, origin - horizon + 1), horizon)
    test = lightgbm_rows(panel, airports, locations, [origin], horizon).set_index("locid")

    # Out-of-fold predictions on the training rows, with airports split into 5 groups
    airport_ids = train["locid"].unique()
    group_of = dict(zip(airport_ids, np.random.default_rng(SEED).permutation(len(airport_ids)) % 5))
    group = train["locid"].map(group_of).values
    out_of_fold = np.zeros(len(train))
    for k in range(5):
        out_of_fold[group == k], _ = fit_predict_lightgbm(train[group != k], train[group == k])

    forecast, booster = fit_predict_lightgbm(train, test)
    low, high = conformal_interval(forecast, scaled_residual(train["y"].values, out_of_fold))
    gain = pd.Series(booster.feature_importance(importance_type="gain"), index=LGBM_FEATURES)
    return pd.DataFrame({"forecast": forecast, "low": low, "high": high}, index=test.index), gain / gain.sum()
