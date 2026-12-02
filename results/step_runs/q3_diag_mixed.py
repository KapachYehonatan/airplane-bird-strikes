"""Diagnostics (exploratory) of the Q3 mixed model (Step 3 A) from its out-of-fold predictions (1990-2023, no holdout)."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from q3_diag_linear import group_ci, variance_component
from q3_step1_baselines import COST_COL, FORMULA, OUT, load_table
from q3_step3_models import fit_mixed, predict_mixed


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    df = load_table()
    folds = pd.read_parquet(OUT / "oof_predictions.parquet")["fold"].values
    rows = pd.read_parquet(OUT / "step3_rows.parquet").loc[df.index]
    df["mass_class"] = df["mass"].replace({"4": "4-5", "5": "4-5"})
    df["owner"] = np.where(df["operator_type"].isin(["business", "private"]), "business/private", "airline/gov")
    y, mu, cost, dollar = df["log_cost"].values, rows["mu_A"].values, rows["cost"].values, rows["dollar_A"].values
    resid = pd.Series(y - mu, index=df.index)
    crps = rows["crps_A"].values
    print(f"A: OOF CRPS {crps.mean():.4f}, RMSE {np.sqrt(np.mean(resid ** 2)):.3f}")

    print("\n== Headroom: CatBoost (all features) vs A", f"{(rows['crps_B'] - rows['crps_A']).mean() / crps.mean():+.2%};",
          "CatBoost with A's information", f"{(rows['crps_B_restricted'] - rows['crps_A']).mean() / crps.mean():+.2%}")

    print("\n== Bias vs variance: in-fold train RMSE (conditional on random effects) vs OOF")
    gaps = []
    for k in range(5):
        train = df[folds != k]
        fit = fit_mixed(train)
        train_rmse = np.sqrt(np.mean((train["log_cost"].values - predict_mixed(fit, train)) ** 2))
        gaps.append((train_rmse, np.sqrt(np.mean(resid[folds == k] ** 2))))
    print("train vs OOF RMSE by fold:", [(round(a, 3), round(b, 3)) for a, b in gaps])
    seen = pd.Series(False, index=df.index)
    for k in range(5):
        train_types = set(df.loc[folds != k, "aircraft"])
        seen[df.index[folds == k]] = df.loc[folds == k, "aircraft"].isin(train_types).values
    print(f"Test reports whose aircraft type was seen in training: {seen.mean():.1%}; OOF RMSE seen {np.sqrt(np.mean(resid[seen] ** 2)):.3f}, "
          f"unseen {np.sqrt(np.mean(resid[~seen] ** 2)):.3f}")

    print("\n== Calibration")
    for col in ["mass_class", "operator_type", "era", "phase_group", "size_level", "engine"]:
        cal = pd.Series(dollar).groupby(df[col].values).sum() / pd.Series(cost).groupby(df[col].values).sum()
        geo = np.exp(-resid.groupby(df[col]).mean())
        cov = rows["cover_A"].groupby(df[col]).mean()
        print(f"{col}:", {lvl: f"$ {cal[lvl]:.2f}, geo {geo[lvl]:.2f}, cov {cov[lvl]:.3f}" for lvl in cal.index})
    print("\nBy mass class x owner (dollar cal, geometric cal, n):")
    for key, sub in df.groupby(["mass_class", "owner"]):
        idx = df.index.get_indexer(sub.index)
        print(f"  {key}: $ {dollar[idx].sum() / cost[idx].sum():.2f}, geo {np.exp(-resid.iloc[idx].mean()):.2f}, n {len(idx)}")

    print("\n== Residual structure (OOF residuals of A)")
    for term in ["C(phase_group):C(mass)", "C(engine):C(size_level)", "C(operator_type):C(mass)", "C(size_level):C(mass)"]:
        d = df.assign(r=resid.values)
        small = smf.ols("r ~ 1", d).fit()
        big = smf.ols("r ~ " + term.replace(":", " * ").replace("C(", "C(").replace(")*", ") * "), d).fit()
        print(f"  {term}: share of OOF residual variance explained (adjusted) {big.rsquared_adj:+.4f}, F p = {big.f_pvalue:.3g}")
    comps = pd.DataFrame({
        "airport": variance_component(resid, df["airport_id"]),
        "named operator": variance_component(resid, df["operator"].where(df["operator_type"].eq("airline/other"))),
        "engine model": variance_component(resid, (df["ema"].astype(str) + "-" + df["emo"].astype(str)).where(df["ema"].notna())),
        "FAA region": variance_component(resid, df["faaregion"]),
        "month": variance_component(resid, df["incident_month"]),
    }).T
    print("Variance components of OOF residuals:\n", comps.round(3).to_string())
    year_trend = np.polyfit(df["incident_year"] - 2006, resid.values, 1)[0] * 10
    print(f"Residual trend per decade {year_trend:+.3f}")

    print("\n== Stability and influence")
    full = fit_mixed(df)
    for col in ["aircraft", "species"]:
        eff = full["effects"][col]
        n = df[col].value_counts()
        big_n = n[n >= 20].index
        print(f"{col}: effects SD {eff.std():.3f}; levels with >= 20 reports {len(big_n)} ({n[big_n].sum() / len(df):.0%} of reports)")
    top = np.argsort(crps)[::-1][: len(crps) // 100]
    print(f"Top 1% of reports by CRPS hold {crps[top].sum() / crps.sum():.1%} of CRPS")
