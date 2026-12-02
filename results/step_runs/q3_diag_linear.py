"""Diagnostics (exploratory) of the Q3 Step 1 linear model from its out-of-fold predictions (1990-2023, no holdout)."""
import lightgbm as lgb
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

from q3_step1_baselines import FORMULA, OUT, SEED, crps_gaussian, fit_predict_ols, load_table


def group_ci(rows, groups, n_boot=2000, seed=SEED):
    """95% percentile CI of a mean over reports, resampling groups."""
    codes, uniques = pd.factorize(groups)
    n_groups = len(uniques)
    sums, counts = np.bincount(codes, weights=rows, minlength=n_groups), np.bincount(codes, minlength=n_groups)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups)
        draws.append((w * sums).sum() / (w * counts).sum())
    return np.percentile(draws, [2.5, 97.5])


def variance_component(resid, labels):
    """Method-of-moments between-group variance of residuals and its share of the residual variance."""
    keep = labels.notna()
    r, g = resid[keep], labels[keep]
    sizes, means = r.groupby(g).size(), r.groupby(g).mean()
    n, k = sizes.sum(), len(sizes)
    msb = (sizes * (means - r.mean()) ** 2).sum() / (k - 1)
    msw = ((r - g.map(means)) ** 2).sum() / (n - k)
    n0 = (n - (sizes ** 2).sum() / n) / (k - 1)
    vb = max((msb - msw) / n0, 0)
    return {"groups": k, "reports": int(n), "var_between": vb, "share_of_resid_var": vb / resid.var()}


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    df = load_table()
    pred = pd.read_parquet(OUT / "oof_predictions.parquet")
    folds = pred["fold"].values
    y, mu, sd = df["log_cost"].values, pred["mu_lin"].values, pred["sd_lin"].values
    resid = pd.Series(y - mu, index=df.index)
    crps = crps_gaussian(y, mu, sd)
    print(f"OOF CRPS {crps.mean():.3f}, RMSE {np.sqrt((resid ** 2).mean()):.3f}")

    print("\n== 1. Headroom")
    sigma_oof = resid.std()
    print(f"Gaussian noise floor at the model's residual SD: E[CRPS] = sigma / sqrt(pi) = {sigma_oof / np.sqrt(np.pi):.3f}")
    # Flexible benchmark: same information, then with omitted features; spread fixed at the linear model's SD so the
    # CRPS difference reflects the mean only
    df["height_airborne"] = np.where(df["airborne"], df["height"], -1.0)
    same = ["mass", "engine", "size_level", "struck", "phase_group", "height_airborne", "tod_level", "operator_type",
            "incident_year"]
    extra = same + ["species", "aircraft", "operator", "num_engs", "incident_month", "sky", "precipitation", "faaregion",
                    "warned"]
    gbm_mu = {}
    for name, features in [("same information", same), ("plus omitted features", extra)]:
        X = df[features].copy()
        for col in X.columns:
            if X[col].dtype == object or str(X[col].dtype) in ("category", "string"):
                X[col] = X[col].astype(str).astype("category")
            else:
                X[col] = X[col].astype(float)
        mu_gbm = np.empty(len(df))
        for k in range(5):
            train, test = folds != k, folds == k
            booster = lgb.train({"objective": "regression", "learning_rate": 0.03, "num_leaves": 15, "min_data_in_leaf": 30,
                                 "feature_fraction": 0.8, "cat_smooth": 20, "seed": SEED, "deterministic": True,
                                 "verbose": -1}, lgb.Dataset(X[train], y[train]), num_boost_round=400)
            mu_gbm[test] = booster.predict(X[test])
        gbm_mu[name] = mu_gbm
        crps_gbm = crps_gaussian(y, mu_gbm, sd)
        diff = crps_gbm - crps
        low, high = group_ci(diff, df["group"].values)
        se_diff = (y - mu_gbm) ** 2 - resid.values ** 2
        slow, shigh = group_ci(se_diff, df["group"].values)
        print(f"LightGBM ({name}): RMSE {np.sqrt(((y - mu_gbm) ** 2).mean()):.3f}, MSE diff {se_diff.mean():+.3f} "
              f"[{slow:+.3f}, {shigh:+.3f}]; CRPS (linear SD) {crps_gbm.mean():.3f}, GBM - linear {diff.mean():+.3f} "
              f"[{low:+.3f}, {high:+.3f}] ({100 * diff.mean() / crps.mean():+.1f}%)")

    # Variance headroom (upper bound): residual SD per segment estimated on the OOF residuals themselves
    print("\nVariance headroom (in-sample on OOF residuals, optimistic):")
    for segment in ["mass", "engine", "operator_type"]:
        seg_sd = resid.groupby(df[segment]).transform("std").values
        c = crps_gaussian(y, mu, seg_sd)
        print(f"  SD by {segment}: CRPS {c.mean():.3f} ({100 * (c.mean() / crps.mean() - 1):+.2f}%)")
    log_sq = np.log(resid ** 2 + 1e-6)
    var_fit = smf.ols(FORMULA.replace("log_cost", "log_sq"), df.assign(log_sq=log_sq)).fit()
    # E[log chi2_1] = -1.27: back out a variance on the original scale
    sd_all = np.sqrt(np.exp(var_fit.fittedvalues + 1.2704))
    c = crps_gaussian(y, mu, sd_all)
    print(f"  SD from all factors (log r^2 regression, R2 {var_fit.rsquared:.3f}): CRPS {c.mean():.3f} "
          f"({100 * (c.mean() / crps.mean() - 1):+.2f}%)")
    sd_mult = np.exp(var_fit.params / 2)
    print("  SD multipliers from log r^2 regression (largest |effect|):")
    print(sd_mult.drop("Intercept").sort_values().round(2).to_string())

    print("\n== 2. Bias vs variance")
    train_rmse, cv_rmse = [], []
    for k in range(5):
        train = df[folds != k]
        fit = smf.ols(FORMULA, train).fit()
        train_rmse.append(np.sqrt(fit.mse_resid * fit.df_resid / fit.nobs))
        cv_rmse.append(np.sqrt((resid[folds == k] ** 2).mean()))
    print(f"In-fold train RMSE {np.mean(train_rmse):.3f} vs OOF RMSE {np.mean(cv_rmse):.3f}")
    rng = np.random.default_rng(SEED)
    for share in [0.25, 0.5, 0.75, 1.0]:
        scores = []
        for k in range(5):
            train = df[folds != k]
            groups = train["group"].unique()
            keep = rng.choice(groups, int(len(groups) * share), replace=False) if share < 1 else groups
            sub = train[train["group"].isin(keep)]
            test = df[folds == k]
            try:
                m, s = fit_predict_ols(sub, test)
            except Exception as error:  # unseen level in a small subsample
                print(f"  share {share}, fold {k}: {type(error).__name__}")
                continue
            scores.append(crps_gaussian(test["log_cost"].values, m, s).mean())
        print(f"  training share {share:.2f}: OOF CRPS {np.mean(scores):.3f} ({len(scores)} folds)")

    print("\n== 3. Calibration")
    slope_fit = sm.OLS(y, sm.add_constant(mu)).fit()
    print(f"Calibration slope (y on OOF mean): {slope_fit.params[1]:.3f} [{slope_fit.conf_int()[1][0]:.3f}, "
          f"{slope_fit.conf_int()[1][1]:.3f}]")
    pit = stats.norm.cdf((y - mu) / sd)
    print("PIT decile shares:", np.histogram(pit, bins=10, range=(0, 1))[0] / len(pit))
    for level in [0.5, 0.8, 0.95]:
        z = stats.norm.ppf(0.5 + level / 2)
        print(f"Coverage {level:.2f}: {(np.abs(y - mu) <= z * sd).mean():.3f}")

    print("\n== 4. Residual structure")
    print("OOF mean residual by level of model features (max |mean|):")
    for col in ["mass", "engine", "size_level", "struck", "phase_group", "height_band", "tod_level", "operator_type", "era"]:
        means = resid.groupby(df[col]).mean()
        print(f"  {col}: {means.abs().max():.3f} ({means.abs().idxmax()})")
    print("Residual SD by level (largest spread):")
    for col in ["mass", "engine", "operator_type", "size_level", "phase_group", "struck"]:
        print(f"  {col}:", resid.groupby(df[col]).std().round(2).to_dict())
    year_fit = sm.OLS(resid.values, sm.add_constant(df["incident_year"].values - 2006)).fit()
    print(f"Residual trend per decade: {10 * year_fit.params[1]:+.3f} [{10 * year_fit.conf_int()[1][0]:+.3f}, "
          f"{10 * year_fit.conf_int()[1][1]:+.3f}]")
    print("Mean residual by month:", resid.groupby(df["incident_month"]).mean().round(2).to_dict())
    print("\nVariance components of OOF residuals (omitted groupings):")
    comps = pd.DataFrame({
        "airport": variance_component(resid, df["airport_id"]),
        "species (identified)": variance_component(resid, df["species"].where(df["species_known"].astype(bool))),
        "named operator": variance_component(resid, df["operator"].where(df["operator_type"].eq("airline/other"))),
        "aircraft type": variance_component(resid, df["aircraft"]),
        "FAA region": variance_component(resid, df["faaregion"]),
    }).T
    print(comps.round(3).to_string())
    print("\nInteraction cells: mean OOF residual by size x mass (n >= 30)")
    cell = resid.groupby([df["size_level"], df["mass"]]).agg(["size", "mean"])
    print(cell[cell["size"] >= 30]["mean"].unstack().round(2).to_string())
    for term in ["C(size_level):C(mass)", "C(phase_group):C(mass)", "C(engine):C(size_level)", "C(struck):C(mass)"]:
        bigger = smf.ols(FORMULA + " + " + term, df).fit()
        small = smf.ols(FORMULA, df).fit()
        f_test = bigger.compare_f_test(small)
        print(f"  + {term}: in-sample R2 +{bigger.rsquared - small.rsquared:.4f}, adj R2 "
              f"{bigger.rsquared_adj - small.rsquared_adj:+.4f}, F p = {f_test[1]:.3g}")

    print("\n== 5. Stability and influence")
    fold_params = pd.DataFrame({k: smf.ols(FORMULA, df[folds != k]).fit().params for k in range(5)})
    full = smf.ols(FORMULA, df).fit()
    ratio = (np.exp(fold_params).std(axis=1) / np.exp(full.params)) / full.bse
    print("Largest fold-to-fold coefficient SD (log scale):")
    print(fold_params.std(axis=1).sort_values(ascending=False).head(6).round(3).to_string())
    cooks = full.get_influence().cooks_distance[0]
    print(f"Max Cook's distance {cooks.max():.4f}; reports with D > 4/n: {(cooks > 4 / len(df)).sum()}")
    top = np.argsort(crps)[::-1][: len(crps) // 100]
    print(f"Top 1% of reports by CRPS hold {crps[top].sum() / crps.sum():.1%} of total CRPS; "
          f"their damage levels: {df['damage_level'].iloc[top].value_counts().to_dict()}")
    z = (y - mu) / sd
    print(f"Share |z| > 3: {(np.abs(z) > 3).mean():.4f} (Gaussian 0.0027); lower tail z < -3: {(z < -3).mean():.4f}, "
          f"upper z > 3: {(z > 3).mean():.4f}")
