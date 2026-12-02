"""Exploratory: who are the unknown-size reports, and does dropping them from training change the final model (I)?

Compares, on the known-size reports only, I trained on all reports (Step 5 OOF rows) with I trained without the
unknown-size reports (same folds, same inner folds procedure).
"""
import numpy as np
import pandas as pd

from q3_step1_baselines import OUT, load_table
from q3_step2_empirical import bootstrap_counts, group_sums, ratio_ci
from q3_step3_models import fit_mixed, inner_folds, predict_mixed, residual_sets_from, score_rows, weighted_capture
from q3_step5_interaction import FORMULA_I, add_interaction_columns

if __name__ == "__main__":
    pd.set_option("display.width", 220)
    df = load_table()
    df["mass_class"] = df["mass"].replace({"4": "4-5", "5": "4-5"})
    df = add_interaction_columns(df)
    folds = pd.read_parquet(OUT / "oof_predictions.parquet")["fold"].values
    step5 = pd.read_parquet(OUT / "step5_rows.parquet").loc[df.index]
    unknown = df["size_level"].eq("Unknown").values

    print("== Unknown-size reports")
    print(f"n {unknown.sum()} ({unknown.mean():.1%} of reports), {step5['cost'][unknown].sum() / step5['cost'].sum():.1%} of cost")
    print("species:", df.loc[unknown, "species"].value_counts().head(8).to_dict())
    print("mass class:", df.loc[unknown, "mass_class"].value_counts().to_dict(),
          "| operator:", df.loc[unknown, "operator_type"].value_counts().to_dict())
    print("years:", df.loc[unknown, "incident_year"].describe()[["min", "50%", "max"]].to_dict())
    r = df["log_cost"].values - step5["mu_I"].values
    print(f"OOF mean log residual {r[unknown].mean():+.2f}, SD {r[unknown].std():.2f}; "
          f"dollar calibration {step5['dollar_I'][unknown].sum() / step5['cost'][unknown].sum():.2f}; "
          f"median cost ${np.median(step5['cost'][unknown]):,.0f} vs known ${np.median(step5['cost'][~unknown]):,.0f}")

    # Refit without unknown-size reports; score known-size test reports
    known = df[~unknown]
    rows = []
    for k in range(5):
        train, test = known[folds[~unknown] != k], known[folds[~unknown] == k]
        sets = residual_sets_from(train, inner_folds(train), lambda part, val: predict_mixed(fit_mixed(part, FORMULA_I), val))
        rows.append(score_rows(test, predict_mixed(fit_mixed(train, FORMULA_I), test), sets, "K"))
    rows = pd.concat(rows).loc[known.index]
    base = step5.loc[known.index]
    cost = base["cost"].values

    counts, codes = bootstrap_counts(known["group"].values, 10_000)
    n_groups = counts.shape[1]
    d = rows["crps_K"].values - base["crps_I"].values
    draws = (counts @ group_sums(d, codes, n_groups)) / (counts @ group_sums(base["crps_I"].values, codes, n_groups))
    print(f"\n== Known-size reports (n {len(known)}): trained without unknowns (K) vs trained on all (I)")
    print(f"CRPS K {rows['crps_K'].mean():.4f} vs I {base['crps_I'].mean():.4f}: {d.mean() / base['crps_I'].mean():+.2%} "
          f"[{np.percentile(draws, 2.5):+.2%}, {np.percentile(draws, 97.5):+.2%}]")
    for m, dollar in [("I", base["dollar_I"].values), ("K", rows["dollar_K"].values)]:
        cal = dollar.sum() / cost.sum()
        by_class = (pd.Series(dollar).groupby(known["mass_class"].values).sum()
                    / pd.Series(cost).groupby(known["mass_class"].values).sum()).round(2).to_dict()
        by_phase = (pd.Series(dollar).groupby(known["phase_group"].values).sum()
                    / pd.Series(cost).groupby(known["phase_group"].values).sum()).round(2).to_dict()
        print(f"{m}: dollar calibration {cal:.3f}, Gini {weighted_capture(dollar, cost, np.ones(len(cost)))[0]:.3f}; "
              f"by class {by_class}; by phase {by_phase}")

    full_all, full_known = fit_mixed(df, FORMULA_I), fit_mixed(known, FORMULA_I)
    shared = [c for c in full_known["columns"] if c in full_all["columns"]]
    diff = np.array([full_known["beta"][full_known["columns"].index(c)] - full_all["beta"][full_all["columns"].index(c)]
                     for c in shared])
    print(f"\nFull-fit coefficients (log scale), known-only minus all: max |diff| {np.abs(diff).max():.3f} "
          f"({shared[int(np.abs(diff).argmax())]}), median |diff| {np.median(np.abs(diff)):.3f}; "
          f"tau aircraft {full_all['tau'][0]:.3f} -> {full_known['tau'][0]:.3f}, species {full_all['tau'][1]:.3f} -> "
          f"{full_known['tau'][1]:.3f}")
