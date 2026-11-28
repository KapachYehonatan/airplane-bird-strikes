"""Diagnostics (exploratory) of the Q2 logistic damage model, from Step 1 out-of-fold predictions."""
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
from q2_step1_baselines import FORMULA, add_design, log_loss_rows
from src.damage_data import build_damage_table

if __name__ == "__main__":
    df = add_design(build_damage_table(pd.read_parquet(f"{ROOT}/data/processed/strikes_clean.parquet"), []))
    oof = pd.read_parquet(f"{OUT}/q2_step1_oof.parquet")
    assert (oof["index_nr"].to_numpy() == df["index_nr"].to_numpy()).all()
    df["fold"], df["p"] = oof["fold"].to_numpy(), oof["p_logit"].to_numpy()
    y = df["damage"].to_numpy()
    df["ll"] = log_loss_rows(y, df["p"].to_numpy())
    df["logit_p"] = np.log(df["p"] / (1 - df["p"]))
    print(f"OOF log loss {df['ll'].mean():.4f} (Step 1: 0.1902)")

    print("\n== 1. Headroom: LightGBM benchmarks on the same folds")
    df["month"] = df["incident_month"]
    df["log_height"] = np.log1p(df["height"])
    base_features = ["size_level", "phase_group", "log_height", "mass_level", "struck_level", "tod_level", "incident_year"]
    extra_features = base_features + ["month", "num_engs", "type_eng", "sky", "precipitation", "warned"]
    for name, features in [("same features", base_features), ("plus omitted features", extra_features)]:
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
        diff = pd.Series(ll - df["ll"].to_numpy()).groupby(df["group"].to_numpy()).sum()
        rng = np.random.default_rng(42)
        n = pd.Series(1, index=df.index).groupby(df["group"].to_numpy()).sum().loc[diff.index].to_numpy()
        d, G = diff.to_numpy(), len(diff)
        boot = [(c * d).sum() / (c * n).sum() for c in (np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(2000))]
        print(f"LightGBM ({name}): log loss {ll.mean():.4f}, AUC {roc_auc_score(y, p_gbm):.4f}, "
              f"PR-AUC {average_precision_score(y, p_gbm):.4f}; GBM - logistic {ll.mean() - df['ll'].mean():+.4f} "
              f"[{np.percentile(boot, 2.5):+.4f}, {np.percentile(boot, 97.5):+.4f}] "
              f"({100 * (ll.mean() / df['ll'].mean() - 1):+.1f}%)", flush=True)
    print(f"Logistic: AUC {roc_auc_score(y, df['p']):.4f}, PR-AUC {average_precision_score(y, df['p']):.4f}")

    print("\n== 2. Bias vs variance: train vs CV log loss")
    for k in range(5):
        train = df["fold"] != k
        fit = smf.glm(FORMULA, data=df[train], family=sm.families.Binomial()).fit()
        print(f"fold {k}: train {log_loss_rows(y[train], fit.predict(df[train])).mean():.4f} | "
              f"CV {df.loc[df['fold'] == k, 'll'].mean():.4f}")

    print("\n== 3. Calibration within segments (observed / predicted)")
    for seg in ["size_level", "phase_group", "mass_level", "height_band", "struck_level", "incident_year", "month"]:
        g = df.groupby(seg)
        print(seg, (g["damage"].sum() / g["p"].sum()).round(3).to_dict())

    print("\n== 4. Residual structure: terms added to the logit of the OOF prediction (offset), one at a time")
    groups = pd.factorize(df["group"])[0]
    base = smf.glm("damage ~ 1", data=df, family=sm.families.Binomial(), offset=df["logit_p"]).fit()
    df["season"] = df["month"].map({12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
                                    6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"})
    df["height_fine"] = np.where(df["airborne"] & df["height"].notna(),
                                 pd.cut(df["height"], [-1, 50, 100, 200, 300, 500, 750, 1000, 1500, 2000, 3000, 5000,
                                                       10000, 40000]).astype(str), "other")
    terms = {"month": "C(month)", "season": "C(season)",
             "size x aircraft mass": "C(size_level):C(mass_level)", "size x phase": "C(size_level):C(phase_group)",
             "phase x height band": "C(phase_group):C(height_band)", "size x height band": "C(size_level):C(height_band)",
             "aircraft mass x phase": "C(mass_level):C(phase_group)", "finer height bands": "C(height_fine)",
             "engine count": "C(num_engs)", "engine type": "C(type_eng)", "sky": "C(sky)", "precipitation": "C(precipitation)",
             "warned": "C(warned)"}
    rows = []
    for name, term in terms.items():
        data = df.copy()
        for col in ["num_engs", "type_eng", "sky", "precipitation", "warned"]:
            data[col] = data[col].astype(str)
        fit = smf.glm(f"damage ~ {term}", data=data, family=sm.families.Binomial(), offset=data["logit_p"]).fit()
        rows.append({"term": name, "df": fit.df_model, "deviance_explained_pct": 100 * (base.deviance - fit.deviance) / base.deviance,
                     "lr_stat": base.deviance - fit.deviance})
    print(pd.DataFrame(rows).sort_values("deviance_explained_pct", ascending=False).round(3).to_string(index=False))

    print("\n== Residual clustering: observed vs predicted by group (groups with >= 30 reports)")
    for col in ["airport_id", "operator", "species"]:
        g = df.dropna(subset=[col]).groupby(col).agg(obs=("damage", "sum"), pred=("p", "sum"), n=("damage", "size"),
                                                     var=("p", lambda s: (s * (1 - s)).sum()))
        g = g[g["n"] >= 30]
        chi2 = ((g["obs"] - g["pred"]) ** 2 / g["var"]).sum()
        ratio = (g["obs"] / g["pred"])
        print(f"{col}: {len(g)} groups, chi2/df {chi2 / len(g):.2f} (1 = no excess), obs/pred 10-90%: "
              f"{ratio.quantile([.1, .9]).round(2).tolist()}")
    worst = df.groupby("species").agg(obs=("damage", "sum"), pred=("p", "sum"), n=("damage", "size"))
    worst = worst[worst["n"] >= 100].assign(ratio=lambda g: g["obs"] / g["pred"]).sort_values("ratio")
    print("species obs/pred (n >= 100), lowest:", worst.head(5).round(2).to_dict("index"))
    print("highest:", worst.tail(5).round(2).to_dict("index"))

    print("\n== 5. Stability: odds ratios across folds; loss concentration")
    coefs = []
    for k in range(5):
        fit = smf.glm(FORMULA, data=df[df["fold"] != k], family=sm.families.Binomial()).fit()
        coefs.append(np.exp(fit.params))
    coefs = pd.DataFrame(coefs)
    spread = (coefs.max() / coefs.min()).sort_values(ascending=False)
    print("max/min OR across folds, largest 6:", spread.head(6).round(2).to_dict())
    share = df.groupby("group")["ll"].sum().sort_values(ascending=False)
    print(f"Top 10 airports' share of total log loss: {share.head(10).sum() / share.sum():.1%}; top:",
          (share.head(5) / share.sum()).round(3).to_dict())
