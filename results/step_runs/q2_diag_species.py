"""Diagnostics (exploratory) of the Q2 species model, from Step 2 out-of-fold predictions."""
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = "C:/Projects/bird-strike-risk"
OUT = "C:/Users/Yonatan/AppData/Local/Temp/claude/9919beaa12ed540b/cfe40b98-1fce-44d0-96d4-670cc1e7c8b4/scratchpad"
sys.path.insert(0, ROOT)
sys.path.insert(0, OUT)
from q2_step1_baselines import add_design, log_loss_rows
from q2_step2_species import fit_species_model, predict
from src.damage_data import build_damage_table


def boot_diff(diff_rows, groups, n_boot=2000, seed=42):
    """Bootstrap over groups of the mean per-report difference; returns 95% CI."""
    codes, uniq = pd.factorize(groups)
    G = len(uniq)
    d, n = np.bincount(codes, weights=diff_rows, minlength=G), np.bincount(codes, minlength=G)
    rng = np.random.default_rng(seed)
    draws = [(c * d).sum() / (c * n).sum() for c in (np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(n_boot))]
    return np.percentile(draws, [2.5, 97.5])


if __name__ == "__main__":
    df = add_design(build_damage_table(pd.read_parquet(f"{ROOT}/data/processed/strikes_clean.parquet"), []))
    oof = pd.read_parquet(f"{OUT}/q2_step2_oof.parquet")
    assert (oof["index_nr"].to_numpy() == df["index_nr"].to_numpy()).all()
    df["fold"], df["p"] = oof["fold"].to_numpy(), oof["p_species"].to_numpy()
    y = df["damage"].to_numpy()
    df["ll"] = log_loss_rows(y, df["p"].to_numpy())
    df["logit_p"] = np.log(df["p"] / (1 - df["p"]))
    total_deviance = 2 * df["ll"].sum()
    print(f"OOF log loss {df['ll'].mean():.4f} (Step 2: 0.1803); total deviance {total_deviance:,.0f}")

    print("\n== 1. Headroom: LightGBM with species, same folds")
    df["month"] = df["incident_month"]
    df["log_height"] = np.log1p(df["height"])
    base = ["size_level", "phase_group", "log_height", "mass_level", "struck_level", "tod_level", "incident_year", "species"]
    extra = base + ["month", "num_engs", "type_eng", "sky", "precipitation", "warned"]
    for name, features in [("same features + species", base), ("plus omitted features", extra)]:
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
        low, high = boot_diff(ll - df["ll"].to_numpy(), df["group"].to_numpy())
        print(f"LightGBM ({name}): log loss {ll.mean():.4f}, AUC {roc_auc_score(y, p_gbm):.4f}, PR-AUC "
              f"{average_precision_score(y, p_gbm):.4f}; GBM - species model {ll.mean() - df['ll'].mean():+.4f} "
              f"[{low:+.4f}, {high:+.4f}] ({100 * (ll.mean() / df['ll'].mean() - 1):+.1f}%)", flush=True)

    print("\n== 2. Bias vs variance: in-sample (full fit) vs out-of-fold")
    result, design_info, effects = fit_species_model(df)
    p_in = predict(result, design_info, effects, df)
    print(f"in-sample log loss {log_loss_rows(y, p_in).mean():.4f} vs out-of-fold {df['ll'].mean():.4f}")
    by_n = df.groupby("species")["damage"].transform("size")
    for label, mask in [("species with < 30 reports", by_n < 30), (">= 30", by_n >= 30)]:
        print(f"  {label}: in-sample {log_loss_rows(y[mask], p_in[mask]).mean():.4f}, OOF {df.loc[mask, 'll'].mean():.4f}, "
              f"n {mask.sum():,}")

    print("\n== 3. Calibration within segments (observed / predicted)")
    df["species_group"] = np.where(df["species"].str.startswith("Unknown bird"), "unknown bird", "identified")
    for seg in ["size_level", "phase_group", "mass_level", "height_band", "struck_level", "incident_year", "month",
                "species_group"]:
        g = df.groupby(seg)
        print(seg, (g["damage"].sum() / g["p"].sum()).round(3).to_dict())
    g = df.groupby(["size_level", "species_group"])
    print("size x identified:", (g["damage"].sum() / g["p"].sum()).round(3).to_dict(),
          "n:", g.size().to_dict())

    print("\n== 4. Residual structure: terms added to the OOF logit (offset), one at a time")
    base_fit = smf.glm("damage ~ 1", data=df, family=sm.families.Binomial(), offset=df["logit_p"]).fit()
    df["season"] = df["month"].map({12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
                                    6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"})
    data = df.copy()
    for col in ["num_engs", "type_eng", "sky", "precipitation", "warned"]:
        data[col] = data[col].astype(str)
    terms = {"month": "C(month)", "season": "C(season)", "size x height band": "C(size_level):C(height_band)",
             "aircraft mass x phase": "C(mass_level):C(phase_group)", "size x aircraft mass": "C(size_level):C(mass_level)",
             "size x phase": "C(size_level):C(phase_group)", "species known x size": "C(species_group):C(size_level)",
             "engine count": "C(num_engs)", "warned": "C(warned)", "sky": "C(sky)", "precipitation": "C(precipitation)"}
    rows = []
    for name, term in terms.items():
        fit = smf.glm(f"damage ~ {term}", data=data, family=sm.families.Binomial(), offset=data["logit_p"]).fit()
        rows.append({"term": name, "df": int(fit.df_model),
                     "deviance_explained_pct": 100 * (base_fit.deviance - fit.deviance) / base_fit.deviance,
                     "noise_pct": 100 * fit.df_model / base_fit.deviance})
    for col in ["airport_id", "operator"]:
        counts = df[col].value_counts()
        data["g"] = np.where(df[col].isin(counts[counts >= 30].index), df[col], "other")
        fit = smf.glm("damage ~ C(g)", data=data, family=sm.families.Binomial(), offset=data["logit_p"]).fit()
        rows.append({"term": f"{col} (>= 30 reports, in-sample)", "df": int(fit.df_model),
                     "deviance_explained_pct": 100 * (base_fit.deviance - fit.deviance) / base_fit.deviance,
                     "noise_pct": 100 * fit.df_model / base_fit.deviance})
    print(pd.DataFrame(rows).sort_values("deviance_explained_pct", ascending=False).round(3).to_string(index=False))

    print("\n== 5. Loss concentration")
    share = df.groupby("group")["ll"].sum().sort_values(ascending=False)
    print(f"Top 10 airports' share of log loss: {share.head(10).sum() / share.sum():.1%}")
