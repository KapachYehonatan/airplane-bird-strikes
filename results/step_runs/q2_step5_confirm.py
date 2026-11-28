"""Q2 Step 5: one-time confirmation on Jan-Aug 2026 (Part A: out-of-time prediction; Part B: refit on 2026)."""
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score
from statsmodels.stats.multitest import multipletests

ROOT = "C:/Projects/bird-strike-risk"
OUT = "C:/Users/Yonatan/AppData/Local/Temp/claude/9919beaa12ed540b/cfe40b98-1fce-44d0-96d4-670cc1e7c8b4/scratchpad"
sys.path.insert(0, ROOT)
from src.damage_data import build_damage_table
from src.damage_model import (FORMULA, add_model_columns, calibration_slope, fit_glmm, fit_logistic, fixed_effect_table,
                              log_loss_rows, predict_glmm)
from src.scoring import grouped_bootstrap

FORMULA_2026 = FORMULA.replace(" + C(year_level, Treatment('2016'))", "")

if __name__ == "__main__":
    raw = pd.read_parquet(f"{ROOT}/data/processed/strikes_clean.parquet")
    build = add_model_columns(build_damage_table(raw, [], years=(2016, 2025)))
    log = []
    conf = add_model_columns(build_damage_table(raw, log, years=(2026, 2026)))
    conf = conf[conf["incident_month"] <= 8].reset_index(drop=True)
    y = conf["damage"].to_numpy()
    print(f"2026 Jan-Aug: {len(conf):,} reports, {y.sum()} with damage ({y.mean():.1%}); "
          f"2016-2025 damage share {build['damage'].mean():.1%}")

    print("\n== Part A: models fitted on 2016-2025 predict 2026")
    predict_frame = conf.assign(year_level="2025")
    final = fit_glmm(build)
    logistic = fit_logistic(build)
    p_final = predict_glmm(final, predict_frame)
    p_logistic = logistic.predict(predict_frame).to_numpy()
    p_noskill = np.full(len(conf), build["damage"].mean())
    rows = []
    for name, p in [("No-skill", p_noskill), ("Logistic", p_logistic), ("Final", p_final)]:
        rows.append({"model": name, "log_loss": log_loss_rows(y, p).mean(), "auc": roc_auc_score(y, p),
                     "pr_auc": average_precision_score(y, p), "calibration": y.sum() / p.sum()})
    table = pd.DataFrame(rows).set_index("model")
    table["log_loss_skill"] = 1 - table["log_loss"] / table.loc["No-skill", "log_loss"]
    print(table.round(4).to_string())
    print(f"final calibration slope {calibration_slope(y, p_final):.3f}")
    for name, p_comp in [("final vs logistic", p_logistic), ("final vs no-skill", p_noskill)]:
        r = grouped_bootstrap(y, p_final, p_comp, conf["group"].to_numpy())
        print(name, {k: (round(v, 4) if isinstance(v, float) else tuple(round(x, 4) for x in v))
                     for k, v in r.items() if k in ("diff", "diff_ci", "rel_pct", "rel_ci_pct", "p", "auc_ci", "pr_auc_ci",
                                                     "calibration_ci")})
    print("\nCheck 1/2: calibration (observed / predicted) in 2026")
    for seg in ["incident_month", "size_level", "phase_group"]:
        g = conf.assign(p=p_final).groupby(seg)
        print(seg, (g["damage"].sum() / g["p"].sum()).round(3).to_dict(), "| n", g.size().to_dict())

    print("\n== Part B: frozen specification refitted on 2026 alone")
    refit = fit_glmm(conf, FORMULA_2026)
    print("taus", {k: round(float(v), 3) for k, v in refit["taus"].items()}, "converged", refit["converged"])
    codes, uniques = pd.factorize(conf["group"])
    rng = np.random.default_rng(42)
    draws = []
    for b in range(200):
        counts = np.bincount(rng.integers(0, len(uniques), len(uniques)), minlength=len(uniques))
        fitted = fit_glmm(conf, FORMULA_2026, weights=counts[codes])
        draws.append(fitted["beta"])
        if b % 50 == 0:
            print("bootstrap", b, flush=True)
    draws = pd.DataFrame(draws)
    estimate = refit["beta"]
    ci = draws.quantile([0.025, 0.975]).T
    build_or = fixed_effect_table(final)
    compare = pd.DataFrame({"OR_2026": np.exp(estimate), "low_2026": np.exp(ci[0.025]), "high_2026": np.exp(ci[0.975]),
                            "OR_2016_2025": build_or["OR"].reindex(estimate.index),
                            "low_2016_2025": build_or["low"].reindex(estimate.index),
                            "high_2016_2025": build_or["high"].reindex(estimate.index)})
    compare["same_direction"] = np.sign(np.log(compare["OR_2026"])) == np.sign(np.log(compare["OR_2016_2025"]))
    compare.to_csv(f"{OUT}/q2_step5_effects.csv")
    print(compare.round(2).to_string())

    # Joint Wald test per factor with the bootstrap covariance, BH across factors
    factors = {}
    for name in estimate.index:
        if name != "Intercept":
            factors.setdefault(name.split(")[")[0] + ")", []).append(name)
    tests = []
    for factor, names in factors.items():
        b = estimate[names].to_numpy()
        cov = np.cov(draws[names].to_numpy(), rowvar=False).reshape(len(names), len(names))
        chi2 = float(b @ np.linalg.pinv(cov) @ b)
        tests.append({"factor": factor, "df": len(names), "chi2": chi2, "p": stats.chi2.sf(chi2, len(names))})
    tests = pd.DataFrame(tests)
    tests["q_bh"] = multipletests(tests["p"], method="fdr_bh")[1]
    print(tests.round(4).to_string(index=False))

    print("\nCheck 3: species replication")
    counts_2026 = conf["species"].value_counts()
    shared = [s for s in counts_2026[counts_2026 >= 30].index if s in final["effects"]["species"].index]
    a = final["effects"]["species"].loc[shared, "mean"]
    c = refit["effects"]["species"].loc[shared, "mean"]
    print(f"{len(shared)} species with >= 30 reports in 2026: Pearson r {np.corrcoef(a, c)[0, 1]:.3f}, "
          f"Spearman {stats.spearmanr(a, c).statistic:.3f}")
