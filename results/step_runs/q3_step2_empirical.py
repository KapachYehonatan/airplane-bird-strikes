"""Q3 Step 2: empirical residual distribution by aircraft mass class vs the Step 1 Gaussian (plan approved 2026-12-02).

Same mean model and folds as Step 1. The predictive distribution of a report in class c is mu_i plus the in-fold
training residuals of class c, scaled by 1 / sqrt(1 - h). Dollar mean by smearing within class.
"""
import numpy as np
import pandas as pd
import patsy
from scipy import stats

from q3_step1_baselines import COST_COL, FORMULA, OUT, SEED, crps_gaussian, load_table

N_BOOT, N_BOOT_SECONDARY = 10_000, 2_000
LEVELS = [0.5, 0.8, 0.95]


def crps_empirical(errors, residuals):
    """Exact CRPS of the empirical distribution of `residuals` at each value of `errors` (both on the residual scale)."""
    r = np.sort(residuals)
    n = len(r)
    prefix = np.concatenate([[0.0], np.cumsum(r)])
    k = np.searchsorted(r, errors)
    abs_sum = errors * k - prefix[k] + (prefix[n] - prefix[k]) - errors * (n - k)
    spread = 2 * np.sum(r * (2 * np.arange(1, n + 1) - n - 1)) / (2 * n ** 2)
    return abs_sum / n - spread


def fold_fit(train, test):
    """OLS on the training fold: test means, test Gaussian SDs and leverage-scaled training residuals."""
    y_train, X_train = patsy.dmatrices(FORMULA, train)
    X_test = np.asarray(patsy.build_design_matrices([X_train.design_info], test)[0])
    X_train, y_train = np.asarray(X_train), np.asarray(y_train).ravel()
    xtx_inv = np.linalg.inv(X_train.T @ X_train)
    beta = xtx_inv @ X_train.T @ y_train
    resid = y_train - X_train @ beta
    scale = resid @ resid / (len(y_train) - X_train.shape[1])
    h_train = np.einsum("ij,jk,ik->i", X_train, xtx_inv, X_train)
    h_test = np.einsum("ij,jk,ik->i", X_test, xtx_inv, X_test)
    return X_test @ beta, np.sqrt(scale * (1 + h_test)), resid / np.sqrt(1 - h_train)


def out_of_fold(df, folds, class_col):
    """Per-report scores for the Gaussian (Step 1) and the class-empirical predictive distributions."""
    rows = pd.DataFrame(index=df.index)
    smearing = []
    for k in range(5):
        train, test = df[folds != k], df[folds == k]
        mu, sd, train_resid = fold_fit(train, test)
        e = test["log_cost"].values - mu
        rows.loc[test.index, "mu"] = mu
        # Step 1 Gaussian
        rows.loc[test.index, "crps_gauss"] = crps_gaussian(test["log_cost"].values, mu, sd)
        rows.loc[test.index, "dollar_gauss"] = np.exp(mu + sd ** 2 / 2)
        for level in LEVELS:
            z = stats.norm.ppf(0.5 + level / 2)
            rows.loc[test.index, f"cover{int(level * 100)}_gauss"] = (np.abs(e) <= z * sd).astype(float)
        # Class-specific empirical distribution
        for c in test[class_col].unique():
            r_c = train_resid[(train[class_col] == c).values]
            idx = test.index[(test[class_col] == c).values]
            e_c = e[(test[class_col] == c).values]
            factor = np.mean(np.exp(r_c))
            smearing.append({"fold": k, "class": c, "n_train": len(r_c), "smearing": factor,
                             "gauss_factor": np.exp(np.var(r_c, ddof=1) / 2), "sd": np.std(r_c, ddof=1)})
            rows.loc[idx, "crps_emp"] = crps_empirical(e_c, r_c)
            rows.loc[idx, "dollar_emp"] = np.exp(mu[(test[class_col] == c).values]) * factor
            for level in LEVELS:
                low, high = np.quantile(r_c, [0.5 - level / 2, 0.5 + level / 2])
                rows.loc[idx, f"cover{int(level * 100)}_emp"] = ((e_c >= low) & (e_c <= high)).astype(float)
    rows["cost"] = df[COST_COL].values
    return rows, pd.DataFrame(smearing)


def bootstrap_counts(groups, n_boot, seed=SEED):
    """Group resampling counts (n_boot x n_groups) and the group code of each report."""
    codes, uniques = pd.factorize(groups)
    rng = np.random.default_rng(seed)
    counts = np.stack([np.bincount(rng.integers(0, len(uniques), len(uniques)), minlength=len(uniques))
                       for _ in range(n_boot)])
    return counts, codes


def group_sums(values, codes, n_groups):
    """Sum of a per-report value within each group."""
    return np.bincount(codes, weights=values, minlength=n_groups)


def ratio_ci(counts, codes, num, den):
    """Point ratio sum(num) / sum(den) and its 95% percentile CI over the group bootstrap."""
    n_groups = counts.shape[1]
    draws = (counts @ group_sums(num, codes, n_groups)) / (counts @ group_sums(den, codes, n_groups))
    return num.sum() / den.sum(), *np.percentile(draws, [2.5, 97.5])


def segment_report(rows, segment, counts, codes):
    """Dollar calibration and coverage for both models within each level of a segment, with CIs."""
    out = []
    for level in sorted(segment.unique()):
        mask = (segment == level).values.astype(float)
        rec = {"segment": level, "n": int(mask.sum())}
        for m in ["gauss", "emp"]:
            cal, lo, hi = ratio_ci(counts, codes, rows[f"dollar_{m}"].values * mask, rows["cost"].values * mask)
            rec[f"dollar_{m}"] = f"{cal:.3f} [{lo:.3f}, {hi:.3f}]"
            for level_pct in [50, 80, 95]:
                rec[f"cov{level_pct}_{m}"] = round(rows.loc[mask == 1, f"cover{level_pct}_{m}"].mean(), 3)
        out.append(rec)
    return pd.DataFrame(out).set_index("segment")


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    df = load_table()
    step1 = pd.read_parquet(OUT / "oof_predictions.parquet")
    folds = step1["fold"].values
    df["mass_class"] = df["mass"].replace({"4": "4-5", "5": "4-5"})

    rows, smearing = out_of_fold(df, folds, "mass_class")
    assert np.allclose(rows["mu"].values, step1["mu_lin"].values), "mean model differs from Step 1"
    rows.to_parquet(OUT / "step2_rows.parquet")

    counts, codes = bootstrap_counts(df["group"].values, N_BOOT)
    n_groups = counts.shape[1]
    diff = rows["crps_emp"].values - rows["crps_gauss"].values
    diff_draws = (counts @ group_sums(diff, codes, n_groups)) / (counts @ group_sums(np.ones(len(df)), codes, n_groups))
    rel_draws = (counts @ group_sums(diff, codes, n_groups)) / (counts @ group_sums(rows["crps_gauss"].values, codes, n_groups))
    p_value = 2 * min((diff_draws >= 0).mean(), (diff_draws <= 0).mean())
    print(f"CRPS Gaussian {rows['crps_gauss'].mean():.4f}, empirical {rows['crps_emp'].mean():.4f}")
    print(f"Empirical - Gaussian {diff.mean():+.4f} [{np.percentile(diff_draws, 2.5):+.4f}, {np.percentile(diff_draws, 97.5):+.4f}]; "
          f"{diff.mean() / rows['crps_gauss'].mean():+.2%} [{np.percentile(rel_draws, 2.5):+.2%}, {np.percentile(rel_draws, 97.5):+.2%}]; "
          f"p = {p_value:.4f}")

    secondary = counts[:N_BOOT_SECONDARY]
    for m in ["gauss", "emp"]:
        cal, lo, hi = ratio_ci(secondary, codes, rows[f"dollar_{m}"].values, rows["cost"].values)
        print(f"{m}: dollar calibration {cal:.3f} [{lo:.3f}, {hi:.3f}]; coverage 50/80/95: "
              + ", ".join(f"{rows[f'cover{p}_{m}'].mean():.3f}" for p in [50, 80, 95]))
    cov_diff = rows["cover95_emp"].values - rows["cover95_gauss"].values

    print("\n== By mass class (decision)")
    print(segment_report(rows, df["mass_class"], secondary, codes).to_string())
    print("\nSmearing factor vs Gaussian exp(sd^2/2), mean over folds:")
    print(smearing.groupby("class")[["n_train", "sd", "smearing", "gauss_factor"]].mean().round(3).to_string())

    print("\n== Check 1: by predicted decile and by operator type")
    decile = pd.Series(pd.qcut(rows["mu"], 10, labels=False) + 1, index=df.index)
    print(segment_report(rows, decile, secondary, codes)[["n", "dollar_gauss", "dollar_emp", "cov95_gauss", "cov95_emp"]].to_string())
    print(segment_report(rows, df["operator_type"], secondary, codes)[["n", "dollar_gauss", "dollar_emp", "cov95_gauss", "cov95_emp"]].to_string())

    print("\n== Check 2: sensitivity, classes by engine type (reported only)")
    rows_eng, smearing_eng = out_of_fold(df, folds, "engine")
    d_eng = rows_eng["crps_emp"].values - rows_eng["crps_gauss"].values
    print(f"CRPS empirical-by-engine - Gaussian {d_eng.mean():+.4f} ({d_eng.mean() / rows_eng['crps_gauss'].mean():+.2%})")
    cal, lo, hi = ratio_ci(secondary, codes, rows_eng["dollar_emp"].values, rows_eng["cost"].values)
    print(f"Overall dollar calibration {cal:.3f} [{lo:.3f}, {hi:.3f}]")
    print(segment_report(rows_eng, df["mass_class"], secondary, codes)[["n", "dollar_emp", "cov95_emp"]].to_string())
    print(segment_report(rows_eng, df["engine"], secondary, codes)[["n", "dollar_gauss", "dollar_emp", "cov95_gauss", "cov95_emp"]].to_string())

    print("\n== Check 3: 50% and 80% coverage by class (in the decision table above)")
