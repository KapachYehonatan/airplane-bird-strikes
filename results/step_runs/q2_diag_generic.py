"""Diagnostics (exploratory) of the current Q2 model from its out-of-fold predictions. Usage: script <oof file> <label>."""
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.metrics import average_precision_score, roc_auc_score

from q2_glmm import OUT, load_data, log_loss_rows


def boot_ci(rows, groups, n_boot=2000, seed=42):
    codes, uniq = pd.factorize(groups)
    G = len(uniq)
    d, n = np.bincount(codes, weights=rows, minlength=G), np.bincount(codes, minlength=G)
    rng = np.random.default_rng(seed)
    draws = [(c * d).sum() / (c * n).sum() for c in (np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(n_boot))]
    return np.percentile(draws, [2.5, 97.5])


if __name__ == "__main__":
    oof_file, label = sys.argv[1], sys.argv[2]
    df = load_data()
    oof = pd.read_parquet(f"{OUT}/{oof_file}")
    assert (oof["index_nr"].to_numpy() == df["index_nr"].to_numpy()).all()
    df["p"] = oof["p_new"].to_numpy()
    y = df["damage"].to_numpy()
    df["ll"] = log_loss_rows(y, df["p"].to_numpy())
    df["logit_p"] = np.log(df["p"] / (1 - df["p"]))
    print(f"{label}: OOF log loss {df['ll'].mean():.4f}, AUC {roc_auc_score(y, df['p']):.4f}")

    print("\n== Headroom: LightGBM with species and operator, same folds")
    df["log_height"] = np.log1p(df["height"])
    base = ["size_level", "phase_group", "log_height", "mass_level", "struck_level", "tod_level", "incident_year",
            "species", "operator_group"]
    extra = base + ["incident_month", "num_engs", "type_eng", "sky", "precipitation", "warned"]
    for name, features in [("same information", base), ("plus omitted features", extra)]:
        X = df[features].copy()
        for col in X.columns:
            if col == "num_engs":
                X[col] = X[col].astype(float)
            elif X[col].dtype == object or str(X[col].dtype) in ("category", "string"):
                X[col] = X[col].astype(str).astype("category")
        p_gbm = np.empty(len(df))
        for k in range(5):
            train, test = df["fold"] != k, df["fold"] == k
            booster = lgb.train({"objective": "binary", "learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 50,
                                 "seed": 42, "deterministic": True, "verbose": -1},
                                lgb.Dataset(X[train], y[train]), num_boost_round=300)
            p_gbm[test] = booster.predict(X[test])
        ll = log_loss_rows(y, p_gbm)
        low, high = boot_ci(ll - df["ll"].to_numpy(), df["group"].to_numpy())
        print(f"LightGBM ({name}): log loss {ll.mean():.4f}, AUC {roc_auc_score(y, p_gbm):.4f}; GBM - model "
              f"{ll.mean() - df['ll'].mean():+.4f} [{low:+.4f}, {high:+.4f}] ({100 * (ll.mean() / df['ll'].mean() - 1):+.1f}%)",
              flush=True)

    print("\n== Calibration within segments (observed / predicted)")
    df["species_group"] = np.where(df["species"].str.startswith("Unknown bird"), "unknown bird", "identified")
    for seg in ["size_level", "phase_group", "mass_level", "height_band", "incident_year", "incident_month", "species_group"]:
        g = df.groupby(seg)
        print(seg, (g["damage"].sum() / g["p"].sum()).round(3).to_dict())

    print("\n== Residual structure: terms on the OOF logit (offset), one at a time; noise = df / deviance")
    base_fit = smf.glm("damage ~ 1", data=df, family=sm.families.Binomial(), offset=df["logit_p"]).fit()
    full_dev = 2 * df["ll"].sum()  # deviance of the predictions as they are (offset only, no free parameter)
    print(f"recalibration in the large (intercept): {100 * (full_dev - base_fit.deviance) / full_dev:.3f}% of deviance")
    slope_fit = smf.glm("damage ~ logit_p", data=df, family=sm.families.Binomial()).fit()
    print(f"intercept + slope recalibration: {100 * (full_dev - slope_fit.deviance) / full_dev:.3f}%")
    data = df.copy()
    data["month"] = data["incident_month"].astype(str)
    data["season"] = data["incident_month"].map({12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring",
                                                 5: "spring", 6: "summer", 7: "summer", 8: "summer", 9: "autumn",
                                                 10: "autumn", 11: "autumn"})
    for col in ["num_engs", "type_eng", "sky", "precipitation", "warned"]:
        data[col] = data[col].astype(str)
    terms = {"month": "C(month)", "season": "C(season)", "aircraft mass x phase": "C(mass_level):C(phase_group)",
             "size x height band": "C(size_level):C(height_band)", "size x aircraft mass": "C(size_level):C(mass_level)",
             "size x phase": "C(size_level):C(phase_group)", "size x month": "C(size_level):C(month)",
             "engine count": "C(num_engs)", "engine type": "C(type_eng)", "warned": "C(warned)", "sky": "C(sky)",
             "precipitation": "C(precipitation)"}
    rows = []
    for name, term in terms.items():
        fit = smf.glm(f"damage ~ {term}", data=data, family=sm.families.Binomial(), offset=data["logit_p"]).fit()
        rows.append({"term": name, "df": int(fit.df_model),
                     "explained_pct": 100 * (base_fit.deviance - fit.deviance) / base_fit.deviance,
                     "noise_pct": 100 * fit.df_model / base_fit.deviance})
    counts = df["airport_id"].value_counts()
    data["g"] = np.where(df["airport_id"].isin(counts[counts >= 30].index), df["airport_id"], "other")
    fit = smf.glm("damage ~ C(g)", data=data, family=sm.families.Binomial(), offset=data["logit_p"]).fit()
    rows.append({"term": "airport (>= 30 reports; not testable in airport-grouped CV)", "df": int(fit.df_model),
                 "explained_pct": 100 * (base_fit.deviance - fit.deviance) / base_fit.deviance,
                 "noise_pct": 100 * fit.df_model / base_fit.deviance})
    table = pd.DataFrame(rows)
    table["net_pct"] = table["explained_pct"] - table["noise_pct"]
    print(table.sort_values("net_pct", ascending=False).round(3).to_string(index=False))
