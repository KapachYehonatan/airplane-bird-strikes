"""Q3 Step 6: phase-specific scale on the interaction model (auto-run, 2026-12-02).

Mean: Step 5 I (unchanged). Candidate L: log sigma^2 = phase group + mass class (Gamma GLM, log link, on squared
inner-fold OOF residuals), predictive distribution mu_i + sigma_i * z with z the standardised residuals *of the report's
mass class* (keeps I's class-specific shapes). Check 2 (L_pooled): Step 4's form, z pooled over classes.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from q3_step1_baselines import OUT, load_table
from q3_step2_empirical import bootstrap_counts, crps_empirical, ratio_ci
from q3_step3_models import fit_mixed, inner_folds, predict_mixed, weighted_capture
from q3_step4_scale import LEVELS, SCALE_FORMULA, score_class_sets, score_scale, segment_table
from q3_step5_interaction import FORMULA_I, add_interaction_columns, crps_comparison

N_BOOT, N_BOOT_SECONDARY = 10_000, 2_000


def inner_resid(train, inner, formula):
    """Inner-fold OOF residuals of the mixed model with the given formula."""
    resid = np.empty(len(train))
    for inner_train_idx, inner_val_idx in inner:
        part, val = train.iloc[inner_train_idx], train.iloc[inner_val_idx]
        resid[inner_val_idx] = val["log_cost"].values - predict_mixed(fit_mixed(part, formula), val)
    return resid


def fit_scale(train, resid):
    """Gamma GLM (log link) of squared residuals on phase group + mass class."""
    return smf.glm(SCALE_FORMULA, train.assign(r2=resid ** 2), family=sm.families.Gamma(sm.families.links.Log())).fit()


def score_scale_by_class(test, mu, train, resid, prefix):
    """Location-scale with class-specific standardised residual sets."""
    glm = fit_scale(train, resid)
    sigma_train, sigma_test = np.sqrt(glm.predict(train).values), np.sqrt(glm.predict(test).values)
    z_all = resid / sigma_train
    e = test["log_cost"].values - mu
    out = pd.DataFrame(index=test.index)
    for c in test["mass_class"].unique():
        sel = (test["mass_class"] == c).values
        z, s = z_all[(train["mass_class"] == c).values], sigma_test[sel]
        idx = test.index[sel]
        out.loc[idx, f"crps_{prefix}"] = s * crps_empirical(e[sel] / s, z)
        out.loc[idx, f"dollar_{prefix}"] = np.exp(mu[sel]) * np.exp(np.outer(s, z)).mean(axis=1)
        for level in LEVELS:
            low, high = np.quantile(z, [0.5 - level / 2, 0.5 + level / 2])
            out.loc[idx, f"cover{int(level * 100)}_{prefix}"] = ((e[sel] >= s * low) & (e[sel] <= s * high)).astype(float)
        out.loc[idx, f"above90_{prefix}"] = (e[sel] > s * np.quantile(z, 0.9)).astype(float)
    out[f"sigma_{prefix}"] = sigma_test
    return out


def above90_class_sets(test, mu, train, resid):
    """Share of test reports above the 90% quantile of their class residual set (current model I)."""
    e = test["log_cost"].values - mu
    q90 = pd.Series(resid).groupby(train["mass_class"].values).quantile(0.9)
    return pd.Series((e > q90[test["mass_class"]].values).astype(float), index=test.index)


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    df = load_table()
    df["mass_class"] = df["mass"].replace({"4": "4-5", "5": "4-5"})
    df = add_interaction_columns(df)
    folds = pd.read_parquet(OUT / "oof_predictions.parquet")["fold"].values
    step5 = pd.read_parquet(OUT / "step5_rows.parquet").loc[df.index]

    rows = []
    for k in range(5):
        train, test = df[folds != k], df[folds == k]
        resid = inner_resid(train, inner_folds(train), FORMULA_I)
        mu = predict_mixed(fit_mixed(train, FORMULA_I), test)
        fold_rows = score_class_sets(test, mu, train, resid, "I")
        fold_rows["above90_I"] = above90_class_sets(test, mu, train, resid)
        fold_rows = fold_rows.join(score_scale_by_class(test, mu, train, resid, "L"))
        fold_rows = fold_rows.join(score_scale(test, mu, train, resid, SCALE_FORMULA, "L_pooled"))
        rows.append(fold_rows)
        print(f"fold {k} done", flush=True)
    rows = pd.concat(rows).loc[df.index]
    rows["cost"] = step5["cost"].values
    assert np.allclose(rows["crps_I"].values, step5["crps_I"].values), "I rescoring differs from Step 5"
    rows.to_parquet(OUT / "step6_rows.parquet")

    counts, codes = bootstrap_counts(df["group"].values, N_BOOT)
    print("\n== Primary: CRPS vs I (paired bootstrap over airport groups, B = 10,000)")
    print(crps_comparison(rows, counts, codes, "L", base="I"))
    print(crps_comparison(rows, counts, codes, "L_pooled", base="I") + " (check 2, reported only)")

    secondary = counts[:N_BOOT_SECONDARY]
    cost = rows["cost"].values
    print("\n== Overall (CIs from 2,000 draws; Gini from 500)")
    for m in ["I", "L", "L_pooled"]:
        cal, lo, hi = ratio_ci(secondary, codes, rows[f"dollar_{m}"].values, cost)
        gini, top10, top20 = weighted_capture(rows[f"dollar_{m}"].values, cost, np.ones(len(df)))
        g = np.array([weighted_capture(rows[f"dollar_{m}"].values, cost, c[codes].astype(float))[0] for c in secondary[:500]])
        print(f"{m}: dollar calibration {cal:.3f} [{lo:.3f}, {hi:.3f}]; Gini {gini:.3f} [{np.percentile(g, 2.5):.3f}, "
              f"{np.percentile(g, 97.5):.3f}], top 10% {top10:.3f}, top 20% {top20:.3f}; coverage 50/80/95 "
              + " / ".join(f"{rows[f'cover{p}_{m}'].mean():.3f}" for p in [50, 80, 95]))

    print("\n== Decision: dollar calibration by phase, by mass class, by predicted decile")
    print(segment_table(rows, df["phase_group"], secondary, codes, ["I", "L"]).to_string())
    print(segment_table(rows, df["mass_class"], secondary, codes, ["I", "L"]).to_string())
    for m in ["I", "L"]:
        decile = pd.qcut(rows[f"dollar_{m}"], 10, labels=False).values
        dec = pd.Series(rows[f"dollar_{m}"].values).groupby(decile).sum() / pd.Series(cost).groupby(decile).sum()
        print(f"{m} by predicted decile:", dec.round(2).tolist())

    print("\n== Check 1: phase x class cells (n >= 50), operator type")
    cell = df["phase_group"] + " | " + df["mass_class"]
    print(segment_table(rows, cell, secondary, codes, ["I", "L"], min_n=50).to_string())
    print(segment_table(rows, df["operator_type"], secondary, codes, ["I", "L"]).to_string())

    print("\n== Check 2: pooled-shape version (Step 4 form) on I's mean")
    print(segment_table(rows, df["phase_group"], secondary, codes, ["L_pooled"]).to_string())
    print(segment_table(rows, df["mass_class"], secondary, codes, ["L_pooled"]).to_string())

    print("\n== Check 3: coverage 50 / 80 / 95% and share above the predicted 90% quantile, by phase")
    for m in ["I", "L"]:
        cols = [f"cover50_{m}", f"cover80_{m}", f"cover95_{m}", f"above90_{m}"]
        print(m, "\n", rows.groupby(df["phase_group"].values)[cols].mean().round(3).to_string())

    print("\n== Scale model, full 1990-2023 OOF residuals of I (exploratory): SD multipliers exp(gamma / 2)")
    full = fit_scale(df, df["log_cost"].values - step5["mu_I"].values)
    conf = full.conf_int()
    print(pd.DataFrame({"sd_multiplier": np.exp(full.params / 2), "ci_low": np.exp(conf[0] / 2),
                        "ci_high": np.exp(conf[1] / 2)}).round(3).to_string())
