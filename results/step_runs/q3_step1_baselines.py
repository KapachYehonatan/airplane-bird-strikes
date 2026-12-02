"""Q3 Step 1: no-skill vs constant-variance linear model on log repair cost (plan approved 2026-12-02).

Out-of-fold predictive distributions from 5-fold GroupKFold by airport; CRPS (Gaussian closed form) as primary metric;
paired bootstrap over airport groups. Exploratory effects from the full 1990-2023 fit with airport-clustered SEs.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.model_selection import GroupKFold
from statsmodels.stats.multitest import multipletests

PROJECT = Path(r"C:\Projects\bird-strike-risk")
sys.path.append(str(PROJECT))
from src.cost_data import COST_COL, build_cost_table  # noqa: E402
from src.damage_model import add_model_columns  # noqa: E402
from src.filters import drop_holdout  # noqa: E402

OUT = Path(__file__).resolve().parent / "q3_step1_out"
OUT.mkdir(exist_ok=True)
SEED, N_BOOT, N_BOOT_SECONDARY = 42, 10_000, 2_000

FACTORS = {
    "mass": "C(mass, Treatment('4'))",
    "engine": "C(engine, Treatment('jet'))",
    "size": "C(size_level, Treatment('Small'))",
    "struck": "C(struck, Treatment('1'))",
    "phase": "C(phase_group, Treatment('ground'))",
    "height": "C(height_band, Treatment('0-100'))",
    "time of day": "C(tod_level, Treatment('Day'))",
    "operator type": "C(operator_type, Treatment('airline/other'))",
    "era": "C(era, Treatment('1990-99'))",
}
FORMULA = "log_cost ~ " + " + ".join(FACTORS.values())


def load_table():
    """Q3 build table with the Step 1 levels (rare unknowns pooled into the modal level, as planned)."""
    filter_log = []
    df_strikes = drop_holdout(pd.read_parquet(PROJECT / "data/processed/strikes_clean.parquet"), filter_log)
    df = add_model_columns(build_cost_table(df_strikes, filter_log))
    df["mass"] = df["mass_level"].replace("Unknown", "4")
    df["engine"] = df["type_eng"].map({"A": "piston", "C": "turboprop"}).fillna("jet")
    df["struck"] = df["struck_level"].replace("Unknown", "1")
    df["era"] = pd.cut(df["incident_year"], [1989, 1999, 2009, 2015, 2023],
                       labels=["1990-99", "2000-09", "2010-15", "2016-23"]).astype(str)
    df["species_cluster"] = df["species"].where(df["species_known"].astype(bool), "unidentified " + df["index_nr"].astype(str))
    df["aircraft_cluster"] = df["aircraft"].fillna("no type " + df["index_nr"].astype(str))
    return df


def crps_gaussian(y, mu, sigma):
    """CRPS of N(mu, sigma^2) at y (closed form), per observation."""
    z = (y - mu) / sigma
    return sigma * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))


def fit_predict_ols(train, test):
    """OLS on the training fold; Gaussian predictive mean and SD (incl. leverage) for the test fold."""
    y_train, X_train = patsy.dmatrices(FORMULA, train)
    X_test = np.asarray(patsy.build_design_matrices([X_train.design_info], test)[0])
    X_train = np.asarray(X_train)
    fit = sm.OLS(np.asarray(y_train).ravel(), X_train).fit()
    xtx_inv = np.linalg.inv(X_train.T @ X_train)
    leverage = np.einsum("ij,jk,ik->i", X_test, xtx_inv, X_test)
    return X_test @ fit.params, np.sqrt(fit.scale * (1 + leverage))


def out_of_fold(df):
    """Out-of-fold predictive mean and SD for no-skill and the linear model."""
    folds = np.empty(len(df), dtype=int)
    for k, (_, test_idx) in enumerate(GroupKFold(5, shuffle=True, random_state=SEED).split(df, groups=df["group"])):
        folds[test_idx] = k
    pred = pd.DataFrame(index=df.index)
    pred["fold"] = folds
    for k in range(5):
        train, test = df[folds != k], df[folds == k]
        # Levels present in each test fold must have been seen in training
        for col in ["mass", "engine", "size_level", "struck", "phase_group", "height_band", "tod_level", "operator_type", "era"]:
            unseen = set(test[col]) - set(train[col])
            assert not unseen, f"fold {k}: unseen {col} levels {unseen}"
        pred.loc[test.index, "mu_null"] = train["log_cost"].mean()
        pred.loc[test.index, "sd_null"] = train["log_cost"].std()
        mu, sd = fit_predict_ols(train, test)
        pred.loc[test.index, "mu_lin"] = mu
        pred.loc[test.index, "sd_lin"] = sd
    return pred


def report_scores(df, pred):
    """Per-report scores for both models."""
    y, cost = df["log_cost"].values, df[COST_COL].values
    scores = pd.DataFrame({"group": df["group"].values, "cost": cost})
    for m in ["null", "lin"]:
        mu, sd = pred[f"mu_{m}"].values, pred[f"sd_{m}"].values
        scores[f"crps_{m}"] = crps_gaussian(y, mu, sd)
        scores[f"se_{m}"] = (y - mu) ** 2
        scores[f"abs_{m}"] = np.abs(y - mu)
        scores[f"cover_{m}"] = (np.abs(y - mu) <= 1.96 * sd).astype(float)
        scores[f"dollar_{m}"] = np.exp(mu + sd ** 2 / 2)
    return scores


def summarise(scores, weights=None):
    """Metrics from per-report scores (optionally bootstrap-weighted by group counts)."""
    w = np.ones(len(scores)) if weights is None else weights
    total = lambda col: np.sum(w * scores[col].values)  # noqa: E731
    n = w.sum()
    out = {}
    for m in ["null", "lin"]:
        out[f"crps_{m}"] = total(f"crps_{m}") / n
        out[f"rmse_{m}"] = np.sqrt(total(f"se_{m}") / n)
        out[f"cover_{m}"] = total(f"cover_{m}") / n
        out[f"calib_{m}"] = total(f"dollar_{m}") / total("cost")
    out["crps_diff"] = out["crps_lin"] - out["crps_null"]
    out["crps_rel"] = out["crps_diff"] / out["crps_null"]
    out["r2_oof"] = 1 - total("se_lin") / total("se_null")
    return out


def group_bootstrap(scores, n_boot, seed=SEED):
    """Paired bootstrap over groups: returns a dataframe of metric draws."""
    rng = np.random.default_rng(seed)
    codes, uniques = pd.factorize(scores["group"])
    n_groups = len(uniques)
    draws = []
    for _ in range(n_boot):
        group_counts = np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups)
        draws.append(summarise(scores, group_counts[codes]))
    return pd.DataFrame(draws)


def ci(draws, col):
    """95% percentile interval."""
    return np.percentile(draws[col], [2.5, 97.5])


def segment_table(df, pred, by):
    """Calibration and coverage of the linear model by segment."""
    resid = df["log_cost"] - pred["mu_lin"]
    dollar = np.exp(pred["mu_lin"] + pred["sd_lin"] ** 2 / 2)
    cover = (resid.abs() <= 1.96 * pred["sd_lin"]).astype(float)
    table = pd.DataFrame({"n": df.groupby(by).size(),
                          "mean_log_residual": resid.groupby(df[by]).mean(),
                          "dollar_calibration": dollar.groupby(df[by]).sum() / df[COST_COL].groupby(df[by]).sum(),
                          "coverage_95": cover.groupby(df[by]).mean()})
    return table


def effect_table(fit):
    """Cost multipliers with 95% Wald CIs from a fitted (clustered) OLS."""
    conf = fit.conf_int()
    return pd.DataFrame({"multiplier": np.exp(fit.params), "ci_low": np.exp(conf[0]), "ci_high": np.exp(conf[1]),
                         "p": fit.pvalues})


def factor_tests(fit):
    """Joint Wald chi-square test per factor, BH-adjusted across factors."""
    terms = fit.wald_test_terms(scalar=True, skip_single=False)
    table = terms.table.loc[[t for t in terms.table.index if t != "Intercept"]].copy()
    table.index = list(FACTORS)
    table["q_bh"] = multipletests(table["pvalue"], method="fdr_bh")[1]
    return table[["statistic", "df_constraint", "pvalue", "q_bh"]]


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    df = load_table()
    print(f"Reports {len(df):,}; groups {df['group'].nunique():,}")

    pred = out_of_fold(df)
    pred.to_parquet(OUT / "oof_predictions.parquet")
    scores = report_scores(df, pred)
    point = summarise(scores)

    draws = group_bootstrap(scores, N_BOOT)
    draws.to_parquet(OUT / "bootstrap_draws.parquet")
    secondary = draws.iloc[:N_BOOT_SECONDARY]
    p_value = 2 * min((draws["crps_diff"] >= 0).mean(), (draws["crps_diff"] <= 0).mean())

    print("\n== Out-of-fold metrics (95% CI: CRPS from 10,000 draws, others from 2,000)")
    for key in ["crps_null", "crps_lin", "rmse_null", "rmse_lin", "cover_null", "cover_lin", "calib_null", "calib_lin", "r2_oof"]:
        lo, hi = ci(draws if key.startswith("crps") else secondary, key)
        print(f"{key:12s} {point[key]:.3f} [{lo:.3f}, {hi:.3f}]")
    lo, hi = ci(draws, "crps_diff")
    rlo, rhi = ci(draws, "crps_rel")
    print(f"CRPS lin - null {point['crps_diff']:.3f} [{lo:.3f}, {hi:.3f}]; {point['crps_rel']:.1%} [{rlo:.1%}, {rhi:.1%}]; "
          f"p = {p_value:.4f} (bootstrap; 0 means < {2 / N_BOOT})")
    print(f"Median absolute log error: null {scores['abs_null'].median():.3f}, lin {scores['abs_lin'].median():.3f}")

    # Dollar calibration by decile of the linear model's predicted mean log cost
    decile = pd.qcut(pred["mu_lin"], 10, labels=False) + 1
    by_decile = pd.DataFrame({"pred_dollar_mean": scores.groupby(decile.values)["dollar_lin"].mean(),
                              "obs_dollar_mean": scores.groupby(decile.values)["cost"].mean()})
    by_decile["calibration"] = by_decile["pred_dollar_mean"] / by_decile["obs_dollar_mean"]
    by_decile["mean_log_residual"] = (df["log_cost"] - pred["mu_lin"]).groupby(decile).mean().values
    print("\n== Calibration by predicted decile (linear)\n", by_decile.round(3).to_string())

    print("\n== Check 1: calibration and coverage by mass class and era (linear)")
    print(segment_table(df, pred, "mass").round(3).to_string())
    print(segment_table(df, pred, "era").round(3).to_string())

    print("\n== Check 2: CRPS per fold")
    per_fold = scores.groupby(pred["fold"].values)[["crps_null", "crps_lin"]].mean()
    print(per_fold.round(3).to_string())

    # Exploratory effects: full 1990-2023 fit, SEs clustered by airport (reports without an airport as singletons)
    full_airport = smf.ols(FORMULA, df).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df["group"])[0]})
    effects = effect_table(full_airport)
    tests = factor_tests(full_airport)
    print(f"\n== Full fit: R2 {full_airport.rsquared:.3f}, residual SD {np.sqrt(full_airport.scale):.3f}")
    print("Effects (airport-clustered):\n", effects.round(3).to_string())
    print("Factor tests (Wald chi2, BH):\n", tests.round(4).to_string())

    print("\n== Check 3: clustering sensitivity (95% CI half-width on the log scale, ratio to airport clustering)")
    widths = {"airport": (full_airport.conf_int()[1] - full_airport.conf_int()[0]) / 2}
    sensitivity = {}
    for name, col in [("species", "species_cluster"), ("aircraft type", "aircraft_cluster")]:
        fit = smf.ols(FORMULA, df).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df[col])[0]})
        widths[name] = (fit.conf_int()[1] - fit.conf_int()[0]) / 2
        sensitivity[name] = fit
    widths = pd.DataFrame(widths).drop("Intercept")
    widths["max_ratio"] = widths[["species", "aircraft type"]].max(axis=1) / widths["airport"]
    print(widths.round(3).to_string())
    widest = np.maximum.reduce([sensitivity[n].bse for n in sensitivity] + [full_airport.bse])
    wide_ci = pd.DataFrame({"multiplier": np.exp(full_airport.params),
                            "ci_low_widest": np.exp(full_airport.params - 1.96 * widest),
                            "ci_high_widest": np.exp(full_airport.params + 1.96 * widest)})
    print("Widest CIs:\n", wide_ci.round(3).to_string())
    for name, fit in sensitivity.items():
        t = factor_tests(fit)
        print(f"Factor tests clustered by {name}: q =", t["q_bh"].round(4).to_dict())

    effects.join(wide_ci[["ci_low_widest", "ci_high_widest"]]).to_csv(OUT / "effects.csv")
    tests.to_csv(OUT / "factor_tests.csv")
