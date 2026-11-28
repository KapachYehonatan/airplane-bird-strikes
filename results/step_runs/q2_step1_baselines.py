"""Q2 Step 1: no-skill vs logistic baseline for any damage (grouped 5-fold CV by airport, 2016-2025)."""
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = "C:/Projects/bird-strike-risk"
OUT = "C:/Users/Yonatan/AppData/Local/Temp/claude/9919beaa12ed540b/cfe40b98-1fce-44d0-96d4-670cc1e7c8b4/scratchpad"
sys.path.insert(0, ROOT)
from src.damage_data import build_damage_table

HEIGHT_BINS = [-1, 100, 500, 1000, 3000, 10000, np.inf]
HEIGHT_LABELS = ["0-100", "101-500", "501-1000", "1001-3000", "3001-10000", ">10000"]
FORMULA = ("damage ~ C(size_level, Treatment('Small')) + C(phase_group, Treatment('ground'))"
           " + C(height_band, Treatment('0-100')) + C(mass_level, Treatment('4'))"
           " + C(struck_level, Treatment('1')) + C(tod_level, Treatment('Day')) + C(year_level, Treatment('2016'))")


def add_design(df):
    """Categorical model terms (levels fixed in the plan)."""
    df = df.copy()
    df["size_level"] = df["size"].astype(str).replace("nan", "Unknown")
    band = pd.cut(df["height"], HEIGHT_BINS, labels=HEIGHT_LABELS).astype(str)
    # Height is nested in airborne phases: its reference band (0-100 ft) is also the code for non-airborne reports,
    # so height dummies are contrasts among airborne strikes and do not repeat phase's airborne-vs-ground contrast
    df["height_band"] = np.where(~df["airborne"], "0-100", np.where(df["height"].isna(), "airborne unknown", band))
    df["mass_level"] = df["ac_mass"].astype("string").fillna("Unknown").astype(str)
    df["struck_level"] = df["num_struck"].astype(str).replace({"nan": "Unknown", "11-100": "11+", "More than 100": "11+"})
    df["tod_level"] = df["time_of_day"].fillna("Unknown")
    df["year_level"] = df["incident_year"].astype(str)
    df["group"] = df["airport_id"].fillna("no airport " + df["index_nr"].astype(str))
    return df


def log_loss_rows(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def calibration_slope(y, p):
    x = np.log(p / (1 - p))
    fit = sm.GLM(y, sm.add_constant(x), family=sm.families.Binomial()).fit()
    return fit.params[1]


if __name__ == "__main__":
    log = []
    df = add_design(build_damage_table(pd.read_parquet(f"{ROOT}/data/processed/strikes_clean.parquet"), log))
    y = df["damage"].to_numpy()
    print(f"{len(df):,} reports, {y.sum():,} with damage, {df['group'].nunique():,} groups")

    # Grouped 5-fold CV
    folds = np.empty(len(df), dtype=int)
    for k, (_, test_idx) in enumerate(GroupKFold(n_splits=5, shuffle=True, random_state=42).split(df, y, df["group"])):
        folds[test_idx] = k
    p_noskill, p_logit = np.empty(len(df)), np.empty(len(df))
    for k in range(5):
        train, test = folds != k, folds == k
        p_noskill[test] = y[train].mean()
        fit = smf.glm(FORMULA, data=df[train], family=sm.families.Binomial()).fit()
        p_logit[test] = fit.predict(df[test])
        print(f"fold {k}: {test.sum():,} reports, {y[test].sum()} damaging, converged {fit.converged}", flush=True)
    oof = df[["index_nr", "group", "incident_year", "damage", "size_level"]].assign(
        fold=folds, p_noskill=p_noskill, p_logit=p_logit)
    oof.to_parquet(f"{OUT}/q2_step1_oof.parquet")

    # Point metrics
    def metrics(y, p, w=None):
        ll = np.average(log_loss_rows(y, p), weights=w)
        return {"log_loss": ll, "brier": np.average((y - p) ** 2, weights=w),
                "roc_auc": roc_auc_score(y, p, sample_weight=w) if np.ptp(p) > 0 else 0.5,
                "pr_auc": average_precision_score(y, p, sample_weight=w),
                "accuracy": np.average((p >= 0.5) == y, weights=w)}
    point = {m: metrics(y, p) for m, p in [("No-skill", p_noskill), ("Logistic", p_logit)]}
    table = pd.DataFrame(point).T
    table["log_loss_skill"] = 1 - table["log_loss"] / table.loc["No-skill", "log_loss"]
    table["brier_skill"] = 1 - table["brier"] / table.loc["No-skill", "brier"]
    table["calibration"] = [y.sum() / p_noskill.sum(), y.sum() / p_logit.sum()]
    print("\n== Out-of-fold metrics\n" + table.round(4).to_string())
    print(f"calibration slope (logistic): {calibration_slope(y, p_logit):.3f}")

    # Paired bootstrap over groups (B = 10,000, seed 42): weights = how often each group is drawn
    codes, groups = pd.factorize(oof["group"])
    G = len(groups)
    rng = np.random.default_rng(42)
    ll_noskill, ll_logit = log_loss_rows(y, p_noskill), log_loss_rows(y, p_logit)
    group_n = np.bincount(codes, minlength=G)
    group_diff = np.bincount(codes, weights=ll_logit - ll_noskill, minlength=G)
    draws = {"ll_diff": [], "auc": [], "pr_auc": [], "brier_skill": [], "ll_skill": [], "calibration": []}
    for b in range(10_000):
        counts = np.bincount(rng.integers(0, G, G), minlength=G)
        w = counts[codes].astype(float)
        draws["ll_diff"].append((counts * group_diff).sum() / (counts * group_n).sum())
        if b < 10_000:
            keep = w > 0
            draws["auc"].append(roc_auc_score(y[keep], p_logit[keep], sample_weight=w[keep]))
            draws["pr_auc"].append(average_precision_score(y[keep], p_logit[keep], sample_weight=w[keep]))
            ll_n = np.average(ll_noskill[keep], weights=w[keep]); ll_m = np.average(ll_logit[keep], weights=w[keep])
            br_n = np.average((y[keep] - p_noskill[keep]) ** 2, weights=w[keep])
            br_m = np.average((y[keep] - p_logit[keep]) ** 2, weights=w[keep])
            draws["ll_skill"].append(1 - ll_m / ll_n); draws["brier_skill"].append(1 - br_m / br_n)
            draws["calibration"].append(np.sum(w[keep] * y[keep]) / np.sum(w[keep] * p_logit[keep]))
        if b % 2000 == 0:
            print("bootstrap", b, flush=True)
    draws = {k: np.array(v) for k, v in draws.items()}
    pd.DataFrame(draws).to_parquet(f"{OUT}/q2_step1_boot.parquet")
    ci = lambda x: np.percentile(x, [2.5, 97.5]).round(4).tolist()
    d = draws["ll_diff"]
    p_value = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    print(f"\nLog loss, logistic - no-skill: {table.loc['Logistic', 'log_loss'] - table.loc['No-skill', 'log_loss']:.4f} "
          f"{ci(d)}, p = {p_value:.4f}")
    for k in ["ll_skill", "brier_skill", "auc", "pr_auc", "calibration"]:
        print(f"{k} 95% CI: {ci(draws[k])}")

    print("\n== Check 1: calibration by decile and by year (logistic)")
    oof["decile"] = pd.qcut(oof["p_logit"], 10, labels=False)
    print(oof.groupby("decile").agg(mean_pred=("p_logit", "mean"), observed=("damage", "mean"), n=("damage", "size")).round(4).to_string())
    by_year = oof.groupby("incident_year").agg(observed=("damage", "sum"), predicted=("p_logit", "sum"))
    print("obs/pred by year:", (by_year["observed"] / by_year["predicted"]).round(3).to_dict())

    print("\n== Check 2: metrics per fold")
    print(pd.DataFrame({k: {**{f"logistic_{m}": v for m, v in metrics(y[folds == k], p_logit[folds == k]).items()},
                            "noskill_log_loss": metrics(y[folds == k], p_noskill[folds == k])["log_loss"]}
                        for k in range(5)}).T.round(4).to_string())

    print("\n== Effects (exploratory): full 2016-2025 fit, SEs clustered by airport; BH across factor tests")
    full = smf.glm(FORMULA, data=df, family=sm.families.Binomial())
    by_airport = full.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df["group"])[0]})
    by_operator = full.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(
        df["operator"].fillna("no operator " + df["index_nr"].astype(str)))[0]})
    effects = pd.DataFrame({"OR": np.exp(by_airport.params), "low": np.exp(by_airport.conf_int()[0]),
                            "high": np.exp(by_airport.conf_int()[1]), "p": by_airport.pvalues,
                            "low_operator": np.exp(by_operator.conf_int()[0]), "high_operator": np.exp(by_operator.conf_int()[1])})
    effects.to_csv(f"{OUT}/q2_step1_effects.csv")
    print(effects.round(3).to_string())
    terms = by_airport.wald_test_terms(skip_single=False)
    joint = terms.summary_frame()
    from statsmodels.stats.multitest import multipletests
    joint = joint[joint.index != "Intercept"]
    joint["p_bh"] = multipletests(joint["P>chi2"].astype(float), method="fdr_bh")[1]
    print(joint.to_string())
    terms_op = by_operator.wald_test_terms(skip_single=False).summary_frame()
    print("\nJoint tests with operator clustering:\n", terms_op.to_string())
