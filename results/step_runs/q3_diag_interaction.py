"""Diagnostics (exploratory) of the Q3 interaction model (Step 5 I) from its out-of-fold predictions (1990-2023)."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from q3_diag_linear import variance_component
from q3_step1_baselines import OUT, load_table

if __name__ == "__main__":
    pd.set_option("display.width", 220)
    df = load_table()
    df["mass_class"] = df["mass"].replace({"4": "4-5", "5": "4-5"})
    rows = pd.read_parquet(OUT / "step5_rows.parquet").loc[df.index]
    step3 = pd.read_parquet(OUT / "step3_rows.parquet").loc[df.index]
    y, mu, cost, dollar = df["log_cost"].values, rows["mu_I"].values, rows["cost"].values, rows["dollar_I"].values
    resid = pd.Series(y - mu, index=df.index)
    crps = rows["crps_I"].values
    print(f"I: OOF CRPS {crps.mean():.4f}; headroom: CatBoost (all features) vs I "
          f"{(step3['crps_B'].values - crps).mean() / crps.mean():+.2%}, CatBoost with A's information "
          f"{(step3['crps_B_restricted'].values - crps).mean() / crps.mean():+.2%}")

    # Smearing factor used (class residual sets, approximated by the OOF residuals' class mean of exp(r))
    # vs the factor the residuals of each phase x class cell would give
    print("\n== Residual distribution by phase and phase x class: SD, skew, smearing factor mean(exp(r))")
    smear_class = np.exp(resid).groupby(df["mass_class"]).mean()
    table = []
    for keys, sub in resid.groupby([df["phase_group"], df["mass_class"]]):
        if len(sub) < 50:
            continue
        table.append({"phase": keys[0], "class": keys[1], "n": len(sub), "sd": sub.std(), "skew": stats.skew(sub),
                      "smear_cell": np.exp(sub).mean(), "smear_class": smear_class[keys[1]],
                      "ratio_class_over_cell": smear_class[keys[1]] / np.exp(sub).mean(),
                      "smear_cell_trim1": np.exp(sub[sub < sub.quantile(0.99)]).mean()})
    print(pd.DataFrame(table).round(2).to_string(index=False))
    by_phase = pd.DataFrame({"n": resid.groupby(df["phase_group"]).size(), "sd": resid.groupby(df["phase_group"]).std(),
                             "q90": resid.groupby(df["phase_group"]).quantile(0.9),
                             "q99": resid.groupby(df["phase_group"]).quantile(0.99)})
    print(by_phase.round(2).to_string())
    print("Class SD:", resid.groupby(df["mass_class"]).std().round(2).to_dict())

    print("\n== Dollar calibration by phase: dependence on the largest costs")
    for phase, sub in df.groupby("phase_group"):
        idx = df.index.get_indexer(sub.index)
        c, d = cost[idx], dollar[idx]
        top = np.argsort(c)[::-1]
        share_top5 = c[top[:5]].sum() / c.sum()
        print(f"{phase}: cal {d.sum() / c.sum():.2f}; top 5 reports hold {share_top5:.0%} of observed cost; "
              f"cal without top 5 {d[top[5:]].sum() / c[top[5:]].sum():.2f}; median ratio within phase "
              f"{np.median(d / c):.2f}")

    print("\n== PIT-style check: share of observed log cost above the predicted 90% / 99% quantile, by phase")
    for phase, sub in resid.groupby(df["phase_group"]):
        q90, q99 = resid.groupby(df["mass_class"]).quantile(0.9), resid.groupby(df["mass_class"]).quantile(0.99)
        cls = df.loc[sub.index, "mass_class"]
        print(f"{phase}: above q90 {np.mean(sub.values > q90[cls].values):.3f}, above q99 {np.mean(sub.values > q99[cls].values):.3f}")

    print("\n== Residual structure of I: remaining interactions (share of OOF residual variance, adjusted)")
    d = df.assign(r=resid.values)
    for term in ["C(phase_group) * C(size_level)", "C(phase_group) * C(engine)", "C(size_level) * C(mass_class)",
                 "C(height_band) * C(mass_class)", "C(operator_type) * C(mass_class)", "C(struck) * C(mass_class)",
                 "C(era) * C(mass_class)", "C(phase_group) * C(operator_type)"]:
        fit = smf.ols("r ~ " + term, d).fit()
        print(f"  {term}: {fit.rsquared_adj:+.4f}, F p = {fit.f_pvalue:.3g}")
    print("Squared residuals (log) on phase + class (scale structure): ")
    scale = smf.ols("np.log(r ** 2 + 1e-6) ~ C(phase_group) + C(mass_class)", d).fit()
    print(f"  adj R2 {scale.rsquared_adj:+.4f}, F p = {scale.f_pvalue:.3g}")
    comps = pd.DataFrame({"airport": variance_component(resid, df["airport_id"]),
                          "named operator": variance_component(resid, df["operator"].where(df["operator_type"].eq("airline/other"))),
                          "month": variance_component(resid, df["incident_month"])}).T
    print("Variance components of OOF residuals:\n", comps.round(3).to_string())
    print(f"Residual trend per decade {np.polyfit(df['incident_year'] - 2006, resid.values, 1)[0] * 10:+.3f}")
