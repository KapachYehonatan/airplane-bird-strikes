"""Q3 Step 4: location-scale predictive distribution for the mixed model (plan approved 2026-12-02).

Mean: the Step 3 mixed model (unchanged). Spread: log sigma^2 = phase group + mass class, a Gamma GLM (log link) on the
squared inner-fold OOF residuals; predictive distribution mu_i + sigma_i * z with z the pooled standardised residuals.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from q3_step1_baselines import OUT, load_table
from q3_step2_empirical import bootstrap_counts, crps_empirical, group_sums, ratio_ci
from q3_step3_models import fit_mixed, inner_folds, predict_mixed, weighted_capture

N_BOOT, N_BOOT_SECONDARY = 10_000, 2_000
SCALE_FORMULA = "r2 ~ C(phase_group, Treatment('ground')) + C(mass_class, Treatment('4-5'))"
SCALE_FORMULA_WIDE = SCALE_FORMULA + " + C(size_level, Treatment('Small')) + C(operator_type, Treatment('airline/other'))"
LEVELS = [0.5, 0.8, 0.95]


def inner_oof_residuals(train, inner):
    """Mixed-model residuals of each training report from the inner fold that left it out."""
    resid = np.empty(len(train))
    for inner_train_idx, inner_val_idx in inner:
        part, val = train.iloc[inner_train_idx], train.iloc[inner_val_idx]
        resid[inner_val_idx] = val["log_cost"].values - predict_mixed(fit_mixed(part), val)
    return resid


def score_class_sets(test, mu, train, resid, prefix):
    """Current model A: class-specific empirical residual sets."""
    out = pd.DataFrame(index=test.index)
    e = test["log_cost"].values - mu
    for c in test["mass_class"].unique():
        sel = (test["mass_class"] == c).values
        r = resid[(train["mass_class"] == c).values]
        out.loc[test.index[sel], f"crps_{prefix}"] = crps_empirical(e[sel], r)
        out.loc[test.index[sel], f"dollar_{prefix}"] = np.exp(mu[sel]) * np.mean(np.exp(r))
        for level in LEVELS:
            low, high = np.quantile(r, [0.5 - level / 2, 0.5 + level / 2])
            out.loc[test.index[sel], f"cover{int(level * 100)}_{prefix}"] = ((e[sel] >= low) & (e[sel] <= high)).astype(float)
    return out


def score_scale(test, mu, train, resid, formula, prefix):
    """Location-scale: sigma from a Gamma GLM on squared residuals; pooled standardised residuals as the shape."""
    data = train.assign(r2=resid ** 2)
    glm = smf.glm(formula, data, family=sm.families.Gamma(sm.families.links.Log())).fit()
    sigma_train = np.sqrt(glm.predict(data).values)
    sigma_test = np.sqrt(glm.predict(test).values)
    z = resid / sigma_train
    e = test["log_cost"].values - mu
    out = pd.DataFrame(index=test.index)
    out[f"crps_{prefix}"] = sigma_test * crps_empirical(e / sigma_test, z)
    out[f"dollar_{prefix}"] = np.exp(mu) * np.exp(np.outer(sigma_test, z)).mean(axis=1)
    for level in LEVELS:
        low, high = np.quantile(z, [0.5 - level / 2, 0.5 + level / 2])
        out[f"cover{int(level * 100)}_{prefix}"] = ((e >= sigma_test * low) & (e <= sigma_test * high)).astype(float)
    out[f"sigma_{prefix}"] = sigma_test
    return out


def segment_table(rows, segment, counts, codes, models, min_n=1):
    """Dollar calibration (with CI) and 95% coverage per segment level for each model."""
    out = []
    for level in sorted(segment.dropna().unique(), key=str):
        mask = (segment == level).values
        if mask.sum() < min_n:
            continue
        rec = {"segment": level, "n": int(mask.sum())}
        for m in models:
            cal, lo, hi = ratio_ci(counts, codes, rows[f"dollar_{m}"].values * mask, rows["cost"].values * mask)
            rec[f"$cal_{m}"] = f"{cal:.2f} [{lo:.2f}, {hi:.2f}]"
            rec[f"cov95_{m}"] = round(rows.loc[mask, f"cover95_{m}"].mean(), 3)
        out.append(rec)
    return pd.DataFrame(out).set_index("segment")


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    df = load_table()
    folds = pd.read_parquet(OUT / "oof_predictions.parquet")["fold"].values
    step3 = pd.read_parquet(OUT / "step3_rows.parquet").loc[df.index]
    df["mass_class"] = df["mass"].replace({"4": "4-5", "5": "4-5"})

    rows = []
    for k in range(5):
        train, test = df[folds != k], df[folds == k]
        resid = inner_oof_residuals(train, inner_folds(train))
        mu = predict_mixed(fit_mixed(train), test)
        fold_rows = score_class_sets(test, mu, train, resid, "A")
        fold_rows = fold_rows.join(score_scale(test, mu, train, resid, SCALE_FORMULA, "S"))
        fold_rows = fold_rows.join(score_scale(test, mu, train, resid, SCALE_FORMULA_WIDE, "S_wide"))
        fold_rows["mu"] = mu
        rows.append(fold_rows)
        print(f"fold {k} done", flush=True)
    rows = pd.concat(rows).loc[df.index]
    rows["cost"] = step3["cost"].values
    assert np.allclose(rows["crps_A"].values, step3["crps_A"].values), "A rescoring differs from Step 3"
    rows.to_parquet(OUT / "step4_rows.parquet")

    counts, codes = bootstrap_counts(df["group"].values, N_BOOT)
    n_groups = counts.shape[1]
    ones = group_sums(np.ones(len(df)), codes, n_groups)
    print("\n== Primary: CRPS, location-scale (S) vs current (A); paired bootstrap over airport groups, B = 10,000")
    for m in ["S", "S_wide"]:
        d = rows[f"crps_{m}"].values - rows["crps_A"].values
        draws = (counts @ group_sums(d, codes, n_groups)) / (counts @ ones)
        rel = (counts @ group_sums(d, codes, n_groups)) / (counts @ group_sums(rows["crps_A"].values, codes, n_groups))
        p = 2 * min((draws >= 0).mean(), (draws <= 0).mean())
        label = "" if m == "S" else " (check 2, reported only)"
        print(f"{m}: CRPS {rows[f'crps_{m}'].mean():.4f} vs A {rows['crps_A'].mean():.4f}; diff {d.mean():+.4f} "
              f"[{np.percentile(draws, 2.5):+.4f}, {np.percentile(draws, 97.5):+.4f}], {d.mean() / rows['crps_A'].mean():+.2%} "
              f"[{np.percentile(rel, 2.5):+.2%}, {np.percentile(rel, 97.5):+.2%}], p = {p:.4f}{label}")

    secondary = counts[:N_BOOT_SECONDARY]
    cost = rows["cost"].values
    print("\n== Overall")
    for m in ["A", "S", "S_wide"]:
        cal, lo, hi = ratio_ci(secondary, codes, rows[f"dollar_{m}"].values, cost)
        gini, top10, top20 = weighted_capture(rows[f"dollar_{m}"].values, cost, np.ones(len(df)))
        g_draws = np.array([weighted_capture(rows[f"dollar_{m}"].values, cost, c[codes].astype(float))[0]
                            for c in secondary[:500]])
        print(f"{m}: dollar calibration {cal:.3f} [{lo:.3f}, {hi:.3f}]; Gini {gini:.3f} [{np.percentile(g_draws, 2.5):.3f}, "
              f"{np.percentile(g_draws, 97.5):.3f}], top 10% {top10:.3f}, top 20% {top20:.3f}; coverage 50/80/95 "
              + " / ".join(f"{rows[f'cover{p}_{m}'].mean():.3f}" for p in [50, 80, 95]))

    print("\n== Decision: by phase group and by mass class")
    print(segment_table(rows, df["phase_group"], secondary, codes, ["A", "S"]).to_string())
    print(segment_table(rows, df["mass_class"], secondary, codes, ["A", "S"]).to_string())
    for m in ["A", "S"]:
        decile = pd.qcut(rows[f"dollar_{m}"], 10, labels=False).values
        dec = pd.Series(rows[f"dollar_{m}"].values).groupby(decile).sum() / pd.Series(cost).groupby(decile).sum()
        print(f"{m} dollar calibration by predicted decile:", dec.round(2).tolist())

    print("\n== Check 1: phase x mass class cells (n >= 50), operator type, animal size")
    cell = df["phase_group"] + " | " + df["mass_class"]
    print(segment_table(rows, cell, secondary, codes, ["A", "S"], min_n=50).to_string())
    print(segment_table(rows, df["operator_type"], secondary, codes, ["A", "S"]).to_string())
    print(segment_table(rows, df["size_level"], secondary, codes, ["A", "S"]).to_string())

    print("\n== Check 2: wider scale model (+ animal size + operator type), reported only")
    print(segment_table(rows, df["phase_group"], secondary, codes, ["S_wide"]).to_string())
    print(segment_table(rows, df["operator_type"], secondary, codes, ["S_wide"]).to_string())

    print("\n== Check 3: 50 / 80 / 95% coverage by phase")
    for m in ["A", "S"]:
        cov = rows.groupby(df["phase_group"].values)[[f"cover50_{m}", f"cover80_{m}", f"cover95_{m}"]].mean()
        print(m, "\n", cov.round(3).to_string())

    print("\n== Scale model on all 1990-2023 OOF residuals of A (exploratory): SD multipliers exp(gamma / 2)")
    full = smf.glm(SCALE_FORMULA, df.assign(r2=(df["log_cost"].values - step3["mu_A"].values) ** 2),
                   family=sm.families.Gamma(sm.families.links.Log())).fit()
    conf = full.conf_int()
    print(pd.DataFrame({"sd_multiplier": np.exp(full.params / 2), "ci_low": np.exp(conf[0] / 2),
                        "ci_high": np.exp(conf[1] / 2)}).round(3).to_string())
    print("Predicted SD by phase and class (fold mean):")
    print(rows.groupby([df["phase_group"].values, df["mass_class"].values])["sigma_S"].mean().unstack().round(2).to_string())
