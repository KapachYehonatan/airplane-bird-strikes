"""Diagnostics (exploratory) of EB, the Q1 current best: out-of-fold predictions from Step 1's folds only."""
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

OUT = "C:/Users/Yonatan/AppData/Local/Temp/claude/9919beaa12ed540b/cfe40b98-1fce-44d0-96d4-670cc1e7c8b4/scratchpad"
ROOT = "C:/Projects/bird-strike-risk"
sys.path.insert(0, OUT)
sys.path.insert(0, ROOT)
from step1_baselines import GRID, LOG_STEP, airport_loglik, fit_eb, gamma_logpdf, nb_logpmf, poisson_deviance
from scipy.special import logsumexp
from src.airport_year import build_airport_year, load_airport_attributes
from src.filters import drop_holdout

ORIGINS = range(2018, 2023)
rng = np.random.default_rng(42)


def load_table():
    log = []
    strikes = drop_holdout(pd.read_parquet(f"{ROOT}/data/processed/strikes_clean.parquet",
                                           columns=["raw_row_id", "incident_year", "airport_id"]), log)
    traffic = drop_holdout(pd.read_parquet(f"{ROOT}/data/processed/atads_airport_year.parquet"), log, year_col="year")
    return build_airport_year(strikes, traffic, load_airport_attributes(), range(2016, 2024), log)


def posterior(y, expected, k, psi):
    log_post = airport_loglik(y, expected, psi) + gamma_logpdf(GRID, k)[None, :] + LOG_STEP[None, :]
    return np.exp(log_post - logsumexp(log_post, axis=1, keepdims=True))


def predictive(post_weights, mu0, psi, y):
    """Predictive pmf summary: mean, variance, PIT, central-interval coverage, CRPS and two noise floors."""
    keep = post_weights > post_weights.max() * 1e-10
    w, theta = post_weights[keep] / post_weights[keep].sum(), GRID[keep]
    mean = np.sum(w * theta) * mu0
    second = np.sum(w * (theta * mu0 + (theta * mu0) ** 2 * (1 + 1 / psi)))
    var = max(second - mean ** 2, 1e-12)
    upper = int(max(y, mean + 12 * np.sqrt(var) + 20))
    m = np.arange(upper + 1)
    pmf = np.exp(nb_logpmf(m[:, None], theta[None, :] * mu0, psi)) @ w
    pmf /= pmf.sum()
    cdf = np.cumsum(pmf)
    cdf_below = cdf[y - 1] if y > 0 else 0.0
    out = {"mean": mean, "var": var, "pit": cdf_below + rng.uniform() * pmf[y],
           "crps": np.sum((cdf - (m >= y)) ** 2), "expected_crps": np.sum(cdf * (1 - cdf))}
    for level in (0.5, 0.8, 0.95):
        low = np.searchsorted(cdf, (1 - level) / 2)
        high = np.searchsorted(cdf, 1 - (1 - level) / 2)
        out[f"cov{int(level * 100)}"] = low <= y <= high
    # Noise floors: the score if the mean were known exactly (NB year noise with psi, or pure Poisson)
    nb_cdf = np.cumsum(np.exp(nb_logpmf(m, mean, psi)))
    pois_cdf = stats.poisson.cdf(m, mean)
    out["floor_nb"] = np.sum(nb_cdf * (1 - nb_cdf))
    out["floor_poisson"] = np.sum(pois_cdf * (1 - pois_cdf))
    return out


def eb_fold(y_wide, n_wide, train_years, test_year, k=None, psi=None):
    """Fit EB on train_years (or reuse k, psi) and score test_year; also return in-sample deviance."""
    rate = y_wide[train_years].sum() / n_wide[train_years].sum()
    y = y_wide[train_years].to_numpy(float)
    expected = (n_wide[train_years] * rate).to_numpy()
    if k is None:
        k, psi, post, _ = fit_eb(y, expected)
    else:
        post = posterior(y, expected, k, psi)
    theta_mean = post @ GRID
    fitted = theta_mean[:, None] * expected
    train_dev = np.mean([poisson_deviance(a, b) for a, b in zip(y.ravel(), fitted.ravel())])
    last = train_years[-1]
    rows = []
    for i, locid in enumerate(y_wide.index):
        y_next = int(y_wide.loc[locid, test_year])
        pred = predictive(post[i], rate[last] * n_wide.loc[locid, test_year], psi, y_next)
        rows.append({"locid": locid, "test_year": test_year, "y": y_next, "theta": theta_mean[i],
                     "expected_last": expected[i, -1], "y_last": y[i, -1], **pred})
    return pd.DataFrame(rows), k, psi, train_dev


def lightgbm_benchmark(ay, y_wide, n_wide):
    """Flexible benchmark: LightGBM (Poisson) on airport history and attributes, same folds, offset r_t * n_{t+1}."""
    ay = ay.copy()
    ay["log_rate"] = np.log((ay["strikes"] + 0.5) / ay["total_operations"])
    ay["flyway_code"] = ay["flyway"].astype("category").cat.codes
    ay["area_code"] = ay["area"].astype("category").cat.codes
    rate = y_wide.sum() / n_wide.sum()
    feature_rows = []
    for t in range(2016, 2023):
        cur = ay[ay.year == t].set_index("locid")
        hist = ay[ay.year <= t].groupby("locid")
        feat = pd.DataFrame({
            "log_rate_t": cur["log_rate"],
            "log_rate_prev": ay[ay.year == t - 1].set_index("locid")["log_rate"].reindex(cur.index),
            "log_rate_mean": np.log((hist["strikes"].sum() + 0.5) / hist["total_operations"].sum()),
            "log_ops_t": cur["log_operations"],
            "air_carrier_share": cur["air_carrier_share"], "air_taxi_share": cur["air_taxi_share"],
            "military_share": cur["military_share"], "local_share": cur["local_share"],
            "flyway_code": cur["flyway_code"], "area_code": cur["area_code"],
            "log_elevation": np.log(cur["elevation_ft"].clip(lower=1)),
        })
        feat["origin"] = t
        feat["target"] = y_wide[t + 1]
        feat["offset"] = np.log(rate[t] * n_wide[t + 1])
        feature_rows.append(feat.reset_index())
    data = pd.concat(feature_rows, ignore_index=True)
    features = [c for c in data.columns if c not in ("locid", "origin", "target", "offset")]
    params = {"objective": "poisson", "verbose": -1, "seed": 42, "deterministic": True}
    preds = []
    for origin in ORIGINS:
        train = data[data.origin <= origin - 1]  # target year <= origin
        test = data[data.origin == origin]
        booster = lgb.train(params, lgb.Dataset(train[features], train["target"], init_score=train["offset"]),
                            num_boost_round=100)
        mu = np.exp(booster.predict(test[features], raw_score=True) + test["offset"])
        preds.append(pd.DataFrame({"locid": test["locid"], "test_year": origin + 1, "mu_gbm": mu.values}))
    return pd.concat(preds, ignore_index=True)


def main():
    ay = load_table()
    y_wide = ay.pivot(index="locid", columns="year", values="strikes")
    n_wide = ay.pivot(index="locid", columns="year", values="total_operations").astype(float)
    fits = {f["origin"]: f for f in pd.read_pickle(f"{OUT}/step1_fits.pkl")}

    # Out-of-fold predictions of the Step 1 fits (same k, psi), with the full predictive summaries
    oof, train_devs = [], {}
    for origin in ORIGINS:
        frame, _, _, train_dev = eb_fold(y_wide, n_wide, list(range(2016, origin + 1)), origin + 1,
                                         fits[origin]["k"], fits[origin]["psi"])
        frame["origin"] = origin
        oof.append(frame)
        train_devs[origin] = train_dev
    oof = pd.concat(oof, ignore_index=True)
    oof.to_parquet(f"{OUT}/diag_oof.parquet")
    pd.Series(train_devs).to_csv(f"{OUT}/diag_train_dev.csv")
    print("OOF CRPS (should match Step 1, 4.897):", round(oof["crps"].mean(), 3), flush=True)

    # Training window learning curve: last w training years, test years 2021-2023 (refit each)
    curve = []
    for test_year in (2021, 2022, 2023):
        origin = test_year - 1
        for w in range(2, origin - 2015 + 1):
            frame, k, psi, _ = eb_fold(y_wide, n_wide, list(range(origin - w + 1, origin + 1)), test_year)
            curve.append({"test_year": test_year, "window": w, "crps": frame["crps"].mean(),
                          "coverage95": frame["cov95"].mean(), "calibration": frame["y"].sum() / frame["mean"].sum(),
                          "k": k, "psi": psi})
            print(curve[-1], flush=True)
    pd.DataFrame(curve).to_csv(f"{OUT}/diag_window_curve.csv", index=False)

    gbm = lightgbm_benchmark(ay, y_wide, n_wide)
    gbm.to_parquet(f"{OUT}/diag_gbm.parquet")
    print("done")


if __name__ == "__main__":
    main()
