"""Diagnostics (exploratory) of the Q3 Step 2 model: linear mean + empirical residual distribution by mass class."""
import lightgbm as lgb
import numpy as np
import pandas as pd

from q3_diag_linear import group_ci
from q3_step1_baselines import COST_COL, OUT, SEED, load_table
from q3_step2_empirical import crps_empirical, fold_fit


def residual_sets(df, folds, class_cols):
    """Per fold: test-fold errors e = y - mu and the training residual set of each class (classes = tuple of columns)."""
    out = []
    for k in range(5):
        train, test = df[folds != k], df[folds == k]
        mu, _, train_resid = fold_fit(train, test)
        train_key = train[class_cols].astype(str).agg("|".join, axis=1).values
        test_key = test[class_cols].astype(str).agg("|".join, axis=1).values
        sets = {key: train_resid[train_key == key] for key in np.unique(train_key)}
        out.append((train, test, mu, train_resid, train_key, test_key, sets))
    return out


def score_with_sets(df, fold_data, mu_override=None):
    """OOF CRPS, dollar prediction and PIT using class residual sets; optional replacement of the test means."""
    crps, dollar, pit = (pd.Series(np.nan, index=df.index) for _ in range(3))
    for k, (train, test, mu, _, _, test_key, sets) in enumerate(fold_data):
        if mu_override is not None:
            mu = mu_override[test.index]
        e = test["log_cost"].values - mu
        for key in np.unique(test_key):
            sel = test_key == key
            r = sets[key]
            crps[test.index[sel]] = crps_empirical(e[sel], r)
            dollar[test.index[sel]] = np.exp(mu[sel]) * np.mean(np.exp(r))
            pit[test.index[sel]] = np.searchsorted(np.sort(r), e[sel]) / len(r)
    return crps, dollar, pit


def shrunken_group_effect(train_resid, train_groups, test_groups):
    """Out-of-fold shrunken mean training residual per group (method-of-moments variance component, BLUP-style)."""
    r = pd.Series(train_resid)
    g = pd.Series(train_groups)
    keep = g.notna()
    r, g = r[keep], g[keep]
    sizes, means = r.groupby(g).size(), r.groupby(g).mean()
    n, k = sizes.sum(), len(sizes)
    msb = (sizes * (means - r.mean()) ** 2).sum() / (k - 1)
    msw = ((r - g.map(means)) ** 2).sum() / (n - k)
    n0 = (n - (sizes ** 2).sum() / n) / (k - 1)
    tau2 = max((msb - msw) / n0, 0)
    shrunk = means * sizes * tau2 / (sizes * tau2 + msw)
    return pd.Series(test_groups).map(shrunk).fillna(0).values, tau2


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    df = load_table()
    folds = pd.read_parquet(OUT / "oof_predictions.parquet")["fold"].values
    rows = pd.read_parquet(OUT / "step2_rows.parquet")
    df["mass_class"] = df["mass"].replace({"4": "4-5", "5": "4-5"})
    df["owner"] = np.where(df["operator_type"].isin(["business", "private"]), "business/private", "airline/gov")
    current = rows["crps_emp"].values
    print(f"Current OOF CRPS {current.mean():.4f}")

    fold_data = residual_sets(df, folds, ["mass_class"])
    crps, dollar, pit = score_with_sets(df, fold_data)
    assert np.allclose(crps.values, current)
    resid = df["log_cost"] - rows["mu"]

    print("\n== 1. Headroom (mean structure), spread = current class residual sets")
    df["height_airborne"] = np.where(df["airborne"], df["height"], -1.0)
    same = ["mass", "engine", "size_level", "struck", "phase_group", "height_airborne", "tod_level", "operator_type",
            "incident_year"]
    extra = same + ["species", "aircraft", "operator", "num_engs", "incident_month", "sky", "precipitation", "faaregion",
                    "warned"]
    for name, features in [("same information", same), ("plus omitted features", extra)]:
        X = df[features].copy()
        for col in X.columns:
            X[col] = X[col].astype(str).astype("category") if X[col].dtype == object else X[col].astype(float)
        mu_gbm = pd.Series(np.nan, index=df.index)
        for k in range(5):
            train, test = folds != k, folds == k
            booster = lgb.train({"objective": "regression", "learning_rate": 0.03, "num_leaves": 15, "min_data_in_leaf": 30,
                                 "feature_fraction": 0.8, "cat_smooth": 20, "seed": SEED, "deterministic": True,
                                 "verbose": -1}, lgb.Dataset(X[train], df["log_cost"].values[train]), num_boost_round=400)
            mu_gbm[df.index[test]] = booster.predict(X[test])
        c_gbm, _, _ = score_with_sets(df, fold_data, mu_override=mu_gbm.values)
        d = c_gbm.values - current
        lo, hi = group_ci(d, df["group"].values)
        print(f"LightGBM ({name}): CRPS {c_gbm.mean():.4f}, vs current {100 * d.mean() / current.mean():+.2f}% "
              f"[{100 * lo / current.mean():+.2f}, {100 * hi / current.mean():+.2f}]")

    print("\nOut-of-fold shrunken group effects added to the mean (two-stage, exploratory headroom):")
    groupings = {"aircraft type": df["aircraft"],
                 "species": df["species"].where(df["species_known"].astype(bool)),
                 "named operator": df["operator"].where(df["operator_type"].eq("airline/other"))}
    combined = pd.Series(0.0, index=df.index)
    for name, labels in groupings.items():
        mu_new = pd.Series(np.nan, index=df.index)
        taus = []
        for k, (train, test, mu, train_resid, _, _, _) in enumerate(fold_data):
            effect, tau2 = shrunken_group_effect(train_resid, labels[train.index].values, labels[test.index].values)
            mu_new[test.index] = mu + effect
            combined[test.index] += effect
            taus.append(np.sqrt(tau2))
        c_new, _, _ = score_with_sets(df, fold_data, mu_override=mu_new.values)
        d = c_new.values - current
        lo, hi = group_ci(d, df["group"].values)
        print(f"  + {name} (tau {np.mean(taus):.2f}): CRPS {100 * d.mean() / current.mean():+.2f}% "
              f"[{100 * lo / current.mean():+.2f}, {100 * hi / current.mean():+.2f}]")
    c_all, _, _ = score_with_sets(df, fold_data, mu_override=(rows["mu"] + combined).values)
    d = c_all.values - current
    lo, hi = group_ci(d, df["group"].values)
    print(f"  + all three (added separately, may double count): CRPS {100 * d.mean() / current.mean():+.2f}% "
          f"[{100 * lo / current.mean():+.2f}, {100 * hi / current.mean():+.2f}]")

    print("\n== 3. Calibration of the predictive distribution")
    print("PIT decile shares by mass class:")
    for c in sorted(df["mass_class"].unique()):
        sel = (df["mass_class"] == c).values
        print(f"  {c}:", np.round(np.histogram(pit[sel], bins=10, range=(0, 1))[0] / sel.sum(), 3))
    within = df.groupby("mass_class")["log_cost"].transform(lambda s: s)  # placeholder to keep index
    mu_tercile = rows.groupby(df["mass_class"])["mu"].transform(lambda s: pd.qcut(s, 3, labels=False))
    cover = rows["cover95_emp"]
    print("95% coverage by mass class x tercile of predicted mean (spread vs mean within class):")
    print(cover.groupby([df["mass_class"], mu_tercile]).mean().unstack().round(3).to_string())
    print("Residual SD by mass class x tercile of predicted mean:")
    print(resid.groupby([df["mass_class"], mu_tercile]).std().unstack().round(2).to_string())

    print("\n== 4. Business owners: mean or spread?")
    table = pd.DataFrame({
        "n": df.groupby(["mass_class", "owner"]).size(),
        "geometric_cal": np.exp(-resid.groupby([df["mass_class"], df["owner"]]).mean()),
        "resid_sd": resid.groupby([df["mass_class"], df["owner"]]).std(),
        "dollar_cal": rows["dollar_emp"].groupby([df["mass_class"], df["owner"]]).sum()
                      / rows["cost"].groupby([df["mass_class"], df["owner"]]).sum(),
        "cov95": cover.groupby([df["mass_class"], df["owner"]]).mean(),
    })
    print(table.round(3).to_string())
    fold_owner = residual_sets(df, folds, ["mass_class", "owner"])
    c_owner, dollar_owner, _ = score_with_sets(df, fold_owner)
    d = c_owner.values - current
    lo, hi = group_ci(d, df["group"].values)
    print(f"Residual sets by mass class x owner (exploratory headroom): CRPS {100 * d.mean() / current.mean():+.2f}% "
          f"[{100 * lo / current.mean():+.2f}, {100 * hi / current.mean():+.2f}]")
    print("Dollar calibration by operator type with those sets:",
          (dollar_owner.groupby(df["operator_type"]).sum() / rows["cost"].groupby(df["operator_type"]).sum()).round(3).to_dict())
    print("Dollar calibration by mass class with those sets:",
          (dollar_owner.groupby(df["mass_class"]).sum() / rows["cost"].groupby(df["mass_class"]).sum()).round(3).to_dict())

    print("\n== Calibration by era and by year band (dollar, current)")
    print((rows["dollar_emp"].groupby(df["era"]).sum() / rows["cost"].groupby(df["era"]).sum()).round(3).to_dict())

    print("\n== 5. Stability of the smearing factors")
    for c in sorted(df["mass_class"].unique()):
        factors, top_share = [], []
        for (train, test, mu, train_resid, train_key, _, sets) in fold_data:
            r = sets[c]
            w = np.exp(r)
            factors.append(w.mean())
            top_share.append(np.sort(w)[::-1][: max(1, len(w) // 100)].sum() / w.sum())
        print(f"  class {c}: smearing factor by fold {np.round(factors, 2)}, CV {np.std(factors) / np.mean(factors):.3f}; "
              f"top 1% of residuals give {np.mean(top_share):.0%} of the factor")
    obs_top = rows.groupby(df["mass_class"])["cost"].apply(lambda s: s.nlargest(max(1, len(s) // 100)).sum() / s.sum())
    print("Share of observed class cost in the top 1% of reports:", obs_top.round(2).to_dict())
