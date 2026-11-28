"""Q1 Step 4: one-time holdout confirmation (forecast 2024 from 2016-2023, 2025 from 2016-2024), model frozen."""
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = "C:/Projects/bird-strike-risk"
OUT = "C:/Users/Yonatan/AppData/Local/Temp/claude/9919beaa12ed540b/cfe40b98-1fce-44d0-96d4-670cc1e7c8b4/scratchpad"
sys.path.insert(0, ROOT)
from src.airport_year import build_airport_year, load_airport_attributes
from src.filters import filter_rows
from src.rate_model import SIGMA_EB, forecast_scores
from src.scoring import paired_bootstrap, poisson_deviance, poisson_pmf, score_pmf

if __name__ == "__main__":
    # Holdout loaded on purpose: drop_holdout is bypassed here only; 2026 stays out
    log = []
    strikes_raw = pd.read_parquet(f"{ROOT}/data/processed/strikes_clean.parquet",
                                  columns=["raw_row_id", "incident_year", "airport_id"])
    strikes_raw = filter_rows(strikes_raw, strikes_raw["incident_year"] <= 2025, "Step 4: keep years <= 2025 (no 2026)", log)
    traffic = pd.read_parquet(f"{ROOT}/data/processed/atads_airport_year.parquet")
    ay = build_airport_year(strikes_raw, traffic, load_airport_attributes(), range(2016, 2026), log)
    print(pd.DataFrame(log).to_string())
    cv_sample = pd.read_csv(f"{ROOT}/results/tables/05_airport_ranking.csv", index_col="locid")
    y_wide = ay.pivot(index="locid", columns="year", values="strikes")
    n_wide = ay.pivot(index="locid", columns="year", values="total_operations").astype(float)
    print(f"Holdout sample: {len(y_wide)} airports; not in the CV sample: {sorted(set(y_wide.index) - set(cv_sample.index))}; "
          f"CV airports left out: {sorted(set(cv_sample.index) - set(y_wide.index))}")

    rows, fits = [], []
    for origin in (2023, 2024):
        rate = y_wide[origin].sum() / n_wide[origin].sum()
        for locid in y_wide.index:
            y = int(y_wide.loc[locid, origin + 1])
            exposure = n_wide.loc[locid, origin + 1]
            naive = y_wide.loc[locid, origin] / n_wide.loc[locid, origin]
            for model, mu in [("No-skill", rate * exposure), ("Naive", naive * exposure)]:
                rows.append({"model": model, "locid": locid, "origin": origin, "y": y, **score_pmf(poisson_pmf(mu, y), y)})
        for model, sigma in [("EB", SIGMA_EB), ("Random walk", None)]:
            fit, scores = forecast_scores(y_wide, n_wide, origin, sigma)
            fits.append({"model": model, "origin": origin, **{k: fit[k] for k in ["k", "psi", "sigma", "converged"]}})
            rows += scores.assign(model=model).to_dict("records")
            print(model, origin, {k: round(float(fit[k]), 4) for k in ["k", "psi", "sigma"]}, fit["converged"], flush=True)
    hold = pd.DataFrame(rows)
    hold["deviance"] = [poisson_deviance(y, mu) for y, mu in zip(hold["y"], hold["mean"])]
    hold.to_parquet(f"{OUT}/step4_holdout_scores.parquet")
    pd.DataFrame(fits).to_csv(f"{OUT}/step4_fits.csv", index=False)

    MODELS = ["No-skill", "Naive", "EB", "Random walk"]
    g = hold.groupby("model")
    summary = pd.DataFrame({"crps": g["crps"].mean(), "deviance": g["deviance"].mean(),
                            "calibration": g["y"].sum() / g["mean"].sum(), "coverage_95": g["covered"].mean()}).loc[MODELS]
    summary["r2_deviance"] = 1 - summary["deviance"] / summary.loc["No-skill", "deviance"]
    print("\n== Holdout summary (2024-2025, per airport-year)\n" + summary.round(3).to_string())
    n_inf = np.isinf(hold.loc[hold.model == "Naive", "deviance"]).sum()
    print(f"Naive zero forecasts with strikes: {n_inf}")

    per_airport = hold.pivot_table(index="locid", columns="model", values="crps", aggfunc="sum")
    print("\n== Comparisons (paired bootstrap over airports, B = 10,000, seed 42)")
    for model, comp in [("Random walk", "Naive"), ("Random walk", "EB")]:
        r = paired_bootstrap(per_airport[model], per_airport[comp], n_folds=2)
        print(f"{model} vs {comp}: {r['diff']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}], "
              f"{r['rel_pct']:.2f}% [{r['rel_low']:.2f}, {r['rel_high']:.2f}], p = {r['p']:.4f}")

    print("\n== Check 1: by year and by size quartile")
    hold["size_quartile"] = [pd.qcut(n_wide[o], 4, labels=False)[l] + 1 for o, l in zip(hold["origin"], hold["locid"])]
    for seg in ["origin", "size_quartile"]:
        s = hold.groupby([seg, "model"]).agg(crps=("crps", "mean"), coverage_95=("covered", "mean"),
                                             obs=("y", "sum"), pred=("mean", "sum"))
        s["calibration"] = s.pop("obs") / s.pop("pred")
        print(s.unstack("model").round(3).to_string())

    print("\n== Check 2: national level")
    for origin in (2023, 2024):
        r_t = y_wide[origin].sum() / n_wide[origin].sum()
        r_next = y_wide[origin + 1].sum() / n_wide[origin + 1].sum()
        rw = hold[(hold.model == "Random walk") & (hold.origin == origin)]
        print(f"Forecast {origin + 1}: national rate {r_t * 1e4:.3f} -> {r_next * 1e4:.3f} per 10k "
              f"(ratio {r_next / r_t:.3f}); random walk obs/forecast {rw.y.sum() / rw['mean'].sum():.3f}")

    print("\n== Check 3: ranking stability (2023 ranking vs observed rates)")
    ranking = cv_sample.loc[cv_sample.index.intersection(y_wide.index), "rate_per_10k"]
    for year in (2024, 2025):
        observed = (y_wide[year] / n_wide[year] * 1e4).loc[ranking.index]
        rho_all = stats.spearmanr(ranking, observed).statistic
        busy = y_wide.loc[ranking.index, year] >= 20
        rho_busy = stats.spearmanr(ranking[busy], observed[busy]).statistic
        top_model = set(ranking[busy].nlargest(25).index)
        top_obs = set(observed[busy].nlargest(25).index)
        print(f"{year}: Spearman all {rho_all:.3f} (n={len(ranking)}), airports with >= 20 strikes {rho_busy:.3f} "
              f"(n={busy.sum()}); top-25 overlap {len(top_model & top_obs)} of 25")
