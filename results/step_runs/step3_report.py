"""Q1 Step 3 report: random-walk EB vs EB (paired bootstrap), and the three pre-specified checks."""
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

OUT = "C:/Users/Yonatan/AppData/Local/Temp/claude/9919beaa12ed540b/cfe40b98-1fce-44d0-96d4-670cc1e7c8b4/scratchpad"
ROOT = "C:/Projects/bird-strike-risk"
sys.path.insert(0, OUT)
sys.path.insert(0, ROOT)
from step1_baselines import poisson_deviance
from src.airport_year import build_airport_year, load_airport_attributes
from src.filters import drop_holdout

# Same resampling as Step 1
rng = np.random.default_rng(42)
step1 = pd.read_parquet(f"{OUT}/step1_scores.parquet")
airports = np.sort(step1["locid"].unique())
idx = rng.integers(0, len(airports), size=(10_000, len(airports)))
n_folds = 5

eb = pd.read_parquet(f"{OUT}/diag_oof.parquet")       # EB out-of-fold, full predictive summaries
cand = pd.read_parquet(f"{OUT}/step3_oof.parquet")    # random-walk EB
assert np.isclose(eb.crps.mean(), step1.loc[step1.model == "eb", "crps"].mean())

crps_eb = eb.groupby("locid").crps.sum().loc[airports].to_numpy()
crps_cand = cand.groupby("locid").crps.sum().loc[airports].to_numpy()
mean_eb, mean_cand = crps_eb.sum() / (len(airports) * n_folds), crps_cand.sum() / (len(airports) * n_folds)
boot_eb, boot_cand = crps_eb[idx].mean(1) / n_folds, crps_cand[idx].mean(1) / n_folds
diff = boot_cand - boot_eb
rel = boot_cand / boot_eb - 1
p = min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean()))
ci = lambda x: np.percentile(x, [2.5, 97.5])
print("== Primary: mean CRPS per airport-year")
print(f"EB {mean_eb:.3f} [{ci(boot_eb)[0]:.3f}, {ci(boot_eb)[1]:.3f}] | random walk {mean_cand:.3f} "
      f"[{ci(boot_cand)[0]:.3f}, {ci(boot_cand)[1]:.3f}]")
print(f"Random walk - EB: {mean_cand - mean_eb:.3f} [{ci(diff)[0]:.3f}, {ci(diff)[1]:.3f}], "
      f"{100 * (mean_cand / mean_eb - 1):.2f}% [{100 * ci(rel)[0]:.2f}, {100 * ci(rel)[1]:.2f}], p = {p:.4f}")

print("\n== Secondary")
for name, d in [("EB", eb), ("random walk", cand)]:
    dev = np.mean([poisson_deviance(y, m) for y, m in zip(d.y, d["mean"])])
    sp = np.mean([stats.spearmanr(g["mean"], g.y).statistic for _, g in d.groupby("test_year")])
    cov = d.groupby("locid").cov95.sum().loc[airports].to_numpy()[idx].mean(1) / n_folds
    print(f"{name:10s} deviance {dev:.3f} | calibration {d.y.sum() / d['mean'].sum():.3f} | 95% coverage "
          f"{d.cov95.mean():.3f} [{ci(cov)[0]:.3f}, {ci(cov)[1]:.3f}] | 50/80%: {d.cov50.mean():.3f}/{d.cov80.mean():.3f}")

print("\n== Check 1: estimates per fold and profile-likelihood CI for sigma (last fold)")
fits = pd.read_csv(f"{OUT}/step3_fits.csv")
print(fits.round(4).to_string(index=False))
prof = pd.read_csv(f"{OUT}/step3_sigma_profile.csv")
inside = prof[prof.deviance_from_max <= 3.841]
print(f"sigma 95% profile CI (T = 2022): [{inside.sigma.min():.3f}, {inside.sigma.max():.3f}] "
      f"(grid 0.01-1.0, 25 log-spaced points)")
print(prof.round(3).to_string(index=False))

print("\n== Check 2: calibration and 95% coverage by test year, size quartile and forecast decile")
log = []
strikes = drop_holdout(pd.read_parquet(f"{ROOT}/data/processed/strikes_clean.parquet",
                                       columns=["raw_row_id", "incident_year", "airport_id", "person"]), log)
traffic = drop_holdout(pd.read_parquet(f"{ROOT}/data/processed/atads_airport_year.parquet"), log, year_col="year")
attrs = load_airport_attributes()
ay = build_airport_year(strikes, traffic, attrs, range(2016, 2024), log)
carcass = build_airport_year(strikes[strikes.person == "Carcass Found"], traffic, attrs, range(2016, 2024), [])
ops = ay.pivot(index="locid", columns="year", values="total_operations")
for name, d in [("EB", eb), ("random walk", cand)]:
    d["size_quartile"] = [None] * len(d)
    for origin, g in d.groupby("origin"):
        q = pd.qcut(ops[origin], 4, labels=[1, 2, 3, 4])
        d.loc[g.index, "size_quartile"] = g.locid.map(q).astype(int).values
    d["decile"] = pd.qcut(d["mean"], 10, labels=False)
for seg in ["test_year", "size_quartile", "decile"]:
    table = {}
    for name, d in [("EB", eb), ("random walk", cand)]:
        g = d.groupby(seg)
        table[(name, "calibration")] = g.y.sum() / g["mean"].sum()
        table[(name, "cov95")] = g.cov95.mean()
    print(f"\nby {seg}:\n{pd.DataFrame(table).round(3).to_string()}")

print("\n== Check 3: which source moves? Last year's deviation split into carcass-found and other reports")
c_wide = carcass.pivot(index="locid", columns="year", values="strikes")
y_wide = ay.pivot(index="locid", columns="year", values="strikes")
for name, d in [("EB", eb), ("random walk", cand)]:
    share = {o: c_wide.loc[:, 2016:o].sum(1) / y_wide.loc[:, 2016:o].sum(1).replace(0, np.nan) for o in range(2018, 2023)}
    p_c = np.array([share[o].get(l, np.nan) for o, l in zip(d.origin, d.locid)])
    p_c = np.nan_to_num(p_c, nan=0.0)
    c_last = np.array([c_wide.loc[l, o] for o, l in zip(d.origin, d.locid)])
    expected_last = d.theta * d.expected_last
    d["recency_carcass"] = np.log((c_last + 0.5) / (p_c * expected_last + 0.5))
    d["recency_other"] = np.log((d.y_last - c_last + 0.5) / ((1 - p_c) * expected_last + 0.5))
    groups = pd.factorize(d.locid)[0]
    base = smf.glm("y ~ 1", data=d, family=sm.families.Poisson(), offset=np.log(d["mean"])).fit()
    print(f"\n{name}:")
    for term in ["recency_carcass", "recency_other"]:
        m = smf.glm(f"y ~ {term}", data=d, family=sm.families.Poisson(), offset=np.log(d["mean"])).fit(
            cov_type="cluster", cov_kwds={"groups": groups})
        sd = d[term].std()
        lo, hi = m.conf_int().loc[term]
        q = pd.qcut(d[term], 5, labels=False, duplicates="drop")
        quint = (d.groupby(q).y.sum() / d.groupby(q)["mean"].sum()).round(3).tolist()
        print(f"  {term:16s} effect per SD {np.exp(m.params[term] * sd):.3f} [{np.exp(lo * sd):.3f}, {np.exp(hi * sd):.3f}]"
              f", deviance explained {(base.deviance - m.deviance) / base.deviance:.1%}, obs/forecast by quintile {quint}")
    both = smf.glm("y ~ recency_carcass + recency_other", data=d, family=sm.families.Poisson(),
                   offset=np.log(d["mean"])).fit(cov_type="cluster", cov_kwds={"groups": groups})
    print("  together, effect per SD:", {t: round(float(np.exp(both.params[t] * d[t].std())), 3)
                                       for t in ["recency_carcass", "recency_other"]},
          f"deviance explained {(base.deviance - both.deviance) / base.deviance:.1%}")
