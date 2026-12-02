"""Q3 Step 5: phase group x mass class interaction in the mixed model's mean (auto-run, 2026-12-02).

Candidate I: A's fixed effects + 12 phase x class interaction dummies (reference ground and class 4-5), same crossed
random intercepts, same class-specific inner-OOF residual sets. Check 2 (I_sparse): without the en route | 3 and
unknown | 1 terms (n 25 and 10). Comparator: A's Step 3 out-of-fold rows.
"""
import numpy as np
import pandas as pd
from scipy import stats

from q3_step1_baselines import FORMULA, OUT, load_table
from q3_step2_empirical import bootstrap_counts, group_sums, ratio_ci
from q3_step3_models import fit_mixed, inner_folds, predict_mixed, residual_sets_from, score_rows, weighted_capture
from q3_step4_scale import segment_table

N_BOOT, N_BOOT_SECONDARY = 10_000, 2_000
SPARSE_CELLS = ["en route/local|3", "unknown|1"]


def add_interaction_columns(df):
    """Interaction cell labels: 'ref' for ground or class 4-5 (and, for the sparse version, the dropped cells)."""
    cell = df["phase_group"] + "|" + df["mass_class"]
    is_ref = df["phase_group"].eq("ground") | df["mass_class"].eq("4-5")
    df["phase_mass"] = cell.where(~is_ref, "ref")
    df["phase_mass_sparse"] = df["phase_mass"].where(~df["phase_mass"].isin(SPARSE_CELLS), "ref")
    return df


FORMULA_I = FORMULA + " + C(phase_mass, Treatment('ref'))"
FORMULA_I_SPARSE = FORMULA + " + C(phase_mass_sparse, Treatment('ref'))"


def crps_comparison(rows, counts, codes, model, base="A"):
    """Paired group-bootstrap CRPS difference (absolute and relative) of model vs base."""
    n_groups = counts.shape[1]
    d = rows[f"crps_{model}"].values - rows[f"crps_{base}"].values
    draws = (counts @ group_sums(d, codes, n_groups)) / (counts @ group_sums(np.ones(len(d)), codes, n_groups))
    rel = (counts @ group_sums(d, codes, n_groups)) / (counts @ group_sums(rows[f"crps_{base}"].values, codes, n_groups))
    p = 2 * min((draws >= 0).mean(), (draws <= 0).mean())
    return (f"{model}: CRPS {rows[f'crps_{model}'].mean():.4f} vs {base} {rows[f'crps_{base}'].mean():.4f}; diff "
            f"{d.mean():+.4f} [{np.percentile(draws, 2.5):+.4f}, {np.percentile(draws, 97.5):+.4f}], "
            f"{d.mean() / rows[f'crps_{base}'].mean():+.2%} [{np.percentile(rel, 2.5):+.2%}, {np.percentile(rel, 97.5):+.2%}], "
            f"p = {p:.4f}")


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    df = load_table()
    df["mass_class"] = df["mass"].replace({"4": "4-5", "5": "4-5"})
    df = add_interaction_columns(df)
    folds = pd.read_parquet(OUT / "oof_predictions.parquet")["fold"].values
    step3 = pd.read_parquet(OUT / "step3_rows.parquet").loc[df.index]

    rows, gaps = [], []
    for k in range(5):
        train, test = df[folds != k], df[folds == k]
        inner = inner_folds(train)
        fold_rows = pd.DataFrame(index=test.index)
        for name, formula in [("I", FORMULA_I), ("I_sparse", FORMULA_I_SPARSE)]:
            fit = fit_mixed(train, formula)
            sets = residual_sets_from(train, inner, lambda part, val: predict_mixed(fit_mixed(part, formula), val))
            fold_rows = fold_rows.join(score_rows(test, predict_mixed(fit, test), sets, name))
            if name == "I":
                train_rmse = np.sqrt(np.mean((train["log_cost"].values - predict_mixed(fit, train)) ** 2))
                train_rmse_a = np.sqrt(np.mean((train["log_cost"].values - predict_mixed(fit_mixed(train), train)) ** 2))
                gaps.append((k, train_rmse_a, train_rmse, fit["converged"]))
        rows.append(fold_rows)
        print(f"fold {k} done", flush=True)
    rows = pd.concat(rows).loc[df.index]
    for col in ["crps_A", "dollar_A", "cover_A", "mu_A", "cost"]:
        rows[col] = step3[col].values
    rows = rows.rename(columns=lambda c: c.replace("cover_", "cover95_"))
    rows.to_parquet(OUT / "step5_rows.parquet")

    counts, codes = bootstrap_counts(df["group"].values, N_BOOT)
    print("\n== Primary: CRPS vs A (paired bootstrap over airport groups, B = 10,000)")
    print(crps_comparison(rows, counts, codes, "I"))
    print(crps_comparison(rows, counts, codes, "I_sparse") + " (check 2, reported only)")

    secondary = counts[:N_BOOT_SECONDARY]
    y, cost = df["log_cost"].values, rows["cost"].values
    print("\n== Overall (CIs from 2,000 draws; Gini from 500)")
    for m in ["A", "I", "I_sparse"]:
        err = y - rows[f"mu_{m}"].values
        cal, lo, hi = ratio_ci(secondary, codes, rows[f"dollar_{m}"].values, cost)
        gini, top10, top20 = weighted_capture(rows[f"dollar_{m}"].values, cost, np.ones(len(df)))
        g = np.array([weighted_capture(rows[f"dollar_{m}"].values, cost, c[codes].astype(float))[0] for c in secondary[:500]])
        print(f"{m}: RMSE {np.sqrt(np.mean(err ** 2)):.4f}, R2 {1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2):.4f}; "
              f"dollar calibration {cal:.3f} [{lo:.3f}, {hi:.3f}]; Gini {gini:.3f} [{np.percentile(g, 2.5):.3f}, "
              f"{np.percentile(g, 97.5):.3f}], top 10% {top10:.3f}, top 20% {top20:.3f}; 95% coverage "
              f"{rows[f'cover95_{m}'].mean():.3f}")

    print("\n== Decision: dollar calibration by phase, by mass class, by predicted decile")
    print(segment_table(rows, df["phase_group"], secondary, codes, ["A", "I"]).to_string())
    print(segment_table(rows, df["mass_class"], secondary, codes, ["A", "I"]).to_string())
    for m in ["A", "I"]:
        decile = pd.qcut(rows[f"dollar_{m}"], 10, labels=False).values
        dec = pd.Series(rows[f"dollar_{m}"].values).groupby(decile).sum() / pd.Series(cost).groupby(decile).sum()
        print(f"{m} by predicted decile:", dec.round(2).tolist())

    print("\n== Check 1: phase x class cells (n >= 50), operator type; geometric calibration by cell")
    cell = df["phase_group"] + " | " + df["mass_class"]
    table = segment_table(rows, cell, secondary, codes, ["A", "I"], min_n=50)
    for m in ["A", "I"]:
        table[f"mean_log_resid_{m}"] = (pd.Series(y - rows[f"mu_{m}"].values, index=df.index).groupby(cell).mean()
                                        .reindex(table.index).round(2))
    print(table.to_string())
    print(segment_table(rows, df["operator_type"], secondary, codes, ["A", "I"]).to_string())

    print("\n== Check 3: in-fold train RMSE (A, I) vs OOF RMSE")
    oof_a = [np.sqrt(np.mean((y - rows["mu_A"].values)[folds == k] ** 2)) for k in range(5)]
    oof_i = [np.sqrt(np.mean((y - rows["mu_I"].values)[folds == k] ** 2)) for k in range(5)]
    for (k, ta, ti, conv), oa, oi in zip(gaps, oof_a, oof_i):
        print(f"fold {k}: A train {ta:.3f} / OOF {oa:.3f}; I train {ti:.3f} / OOF {oi:.3f}; I converged {conv}")

    print("\n== Interaction multipliers, full 1990-2023 fit (exploratory; model-based REML SEs)")
    full = fit_mixed(df, FORMULA_I)
    cols = [i for i, c in enumerate(full["columns"]) if "phase_mass" in c]
    beta, cov = full["beta"][cols], full["cov_beta"][np.ix_(cols, cols)]
    se = np.sqrt(np.diag(cov))
    n_cell = df["phase_mass"].value_counts()
    names = [full["columns"][i].split("[T.")[1].rstrip("]") for i in cols]
    print(pd.DataFrame({"n": n_cell.reindex(names).values, "multiplier": np.exp(beta), "ci_low": np.exp(beta - 1.96 * se),
                        "ci_high": np.exp(beta + 1.96 * se)}, index=names).round(3).to_string())
    wald = beta @ np.linalg.solve(cov, beta)
    print(f"Joint Wald test of the {len(cols)} terms: chi2 {wald:.1f}, p = {stats.chi2.sf(wald, len(cols)):.2g}; "
          f"tau aircraft {full['tau'][0]:.3f}, species {full['tau'][1]:.3f}, sigma {full['sigma']:.3f}")
    main = [i for i, c in enumerate(full["columns"]) if "phase_group" in c]
    print("Phase main effects (= effect in class 4-5):",
          {full["columns"][i].split("[T.")[1].rstrip("]"): round(float(np.exp(full["beta"][i])), 3) for i in main})
