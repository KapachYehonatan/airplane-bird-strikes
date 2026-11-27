"""Q1 Step 1 report: paired bootstrap over airports, Holm, secondary metrics and pre-specified checks."""
import numpy as np
import pandas as pd
from scipy import stats

OUT = "C:/Users/Yonatan/AppData/Local/Temp/claude/9919beaa12ed540b/cfe40b98-1fce-44d0-96d4-670cc1e7c8b4/scratchpad"
MODELS = ["no_skill", "naive", "eb"]
rng = np.random.default_rng(42)

scores = pd.read_parquet(f"{OUT}/step1_scores.parquet")
fits = pd.read_pickle(f"{OUT}/step1_fits.pkl")
n_folds = scores["origin"].nunique()
airports = np.sort(scores["locid"].unique())
idx = rng.integers(0, len(airports), size=(10_000, len(airports)))


def per_airport(column):
    return scores.pivot_table(index="locid", columns="model", values=column, aggfunc="sum").loc[airports, MODELS]


def ci(draws):
    return np.percentile(draws, [2.5, 97.5])


crps = per_airport("crps")
mean_crps = crps.sum() / (len(airports) * n_folds)
boot = {m: crps[m].to_numpy()[idx].mean(1) / n_folds for m in MODELS}
print("== Mean CRPS per airport-year [95% CI]")
for m in MODELS:
    print(f"{m:9s} {mean_crps[m]:.3f} [{ci(boot[m])[0]:.3f}, {ci(boot[m])[1]:.3f}]")

print("\n== Primary test (EB - comparator), paired bootstrap over airports, Holm across 2")
results = []
for name, comp in [("A: EB vs no-skill", "no_skill"), ("B: EB vs naive", "naive")]:
    diff = boot["eb"] - boot[comp]
    est = mean_crps["eb"] - mean_crps[comp]
    rel = boot["eb"] / boot[comp] - 1
    p = min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean()))
    results.append({"comparison": name, "diff": est, "ci_low": ci(diff)[0], "ci_high": ci(diff)[1],
                    "rel_pct": 100 * (mean_crps["eb"] / mean_crps[comp] - 1),
                    "rel_low": 100 * ci(rel)[0], "rel_high": 100 * ci(rel)[1], "p": p})
res = pd.DataFrame(results)
order = res["p"].argsort().to_numpy()
holm = np.empty(len(res))
running = 0
for rank, i in enumerate(order):
    running = max(running, (len(res) - rank) * res.loc[i, "p"])
    holm[i] = min(1.0, running)
res["p_holm"] = holm
print(res.round(4).to_string(index=False))
print("(p = 0 means no bootstrap draw crossed 0: p < 0.0002)")

print("\n== Secondary metrics")
dev = per_airport("deviance")
n_inf = np.isinf(scores.loc[scores.model == "naive", "deviance"]).sum()
finite_mask = scores.loc[scores.model == "naive"].set_index(["origin", "locid"])["deviance"].pipe(np.isfinite)
finite_keys = finite_mask[finite_mask].index
fin = scores.set_index(["origin", "locid"]).loc[lambda d: d.index.isin(finite_keys)]
print(f"naive: {n_inf} airport-years forecast 0 with strikes (infinite deviance)")
for m in MODELS:
    d_all = scores.loc[scores.model == m, "deviance"].mean()
    d_fin = fin.loc[fin.model == m, "deviance"].mean()
    print(f"{m:9s} mean deviance all {d_all:.3f} | on the {len(finite_keys)} finite airport-years {d_fin:.3f}")
r2 = 1 - dev["eb"].to_numpy()[idx].sum(1) / dev["no_skill"].to_numpy()[idx].sum(1)
print(f"R2_dev EB vs no-skill: {1 - dev['eb'].sum() / dev['no_skill'].sum():.3f} [{ci(r2)[0]:.3f}, {ci(r2)[1]:.3f}]")

cov = per_airport("covered")
for m in MODELS:
    draws = cov[m].to_numpy()[idx].mean(1) / n_folds
    print(f"{m:9s} 95% coverage {cov[m].sum() / (len(airports) * n_folds):.3f} [{ci(draws)[0]:.3f}, {ci(draws)[1]:.3f}]")

y_sum, f_sum = per_airport("y"), per_airport("forecast")
for m in MODELS:
    draws = y_sum[m].to_numpy()[idx].sum(1) / f_sum[m].to_numpy()[idx].sum(1)
    by_fold = scores[scores.model == m].groupby("test_year").apply(lambda d: d.y.sum() / d.forecast.sum())
    print(f"{m:9s} calibration obs/forecast {y_sum[m].sum() / f_sum[m].sum():.3f} [{ci(draws)[0]:.3f}, {ci(draws)[1]:.3f}]"
          f" | by test year {by_fold.round(3).to_dict()}")

print("\n== Spearman, forecast vs observed rate (mean over folds) [95% CI]")
pos = {a: i for i, a in enumerate(airports)}
for m in ["naive", "eb"]:
    d = scores[scores.model == m]
    per_fold = []
    for _, f in d.groupby("test_year"):
        f = f.set_index("locid").loc[airports]
        per_fold.append(((f.forecast / f.operations).to_numpy(), (f.y / f.operations).to_numpy()))
    point = np.mean([stats.spearmanr(a, b).statistic for a, b in per_fold])
    draws = np.array([np.mean([stats.spearmanr(a[ix], b[ix]).statistic for a, b in per_fold]) for ix in idx[:2000]])
    print(f"{m:9s} {point:.3f} [{ci(draws)[0]:.3f}, {ci(draws)[1]:.3f}] (CI from 2,000 draws)")

print("\n== Check 1: by traffic-size quartile (operations in year T)")
q = scores.groupby(["size_quartile", "model"]).agg(crps=("crps", "mean"), coverage=("covered", "mean"),
                                                   calibration=("y", "sum"), forecast=("forecast", "sum"))
q["calibration"] = q["calibration"] / q.pop("forecast")
print(q.unstack("model").round(3).to_string())

print("\n== Check 2: by test year")
f = scores.groupby(["test_year", "model"]).agg(crps=("crps", "mean"), coverage=("covered", "mean"))
print(f.unstack("model").round(3).to_string())
diff_by_year = scores.pivot_table(index=["test_year", "locid"], columns="model", values="crps")
print("EB - naive CRPS by test year:", (diff_by_year.eb - diff_by_year.naive).groupby("test_year").mean().round(3).to_dict())

print("\n== Check 3: EB estimates per fold")
for fit in fits:
    smr, theta = fit["smr"], fit["theta_mean"]
    away = np.abs(smr - 1) > 0.2
    weight = (theta[away] - 1) / (smr[away] - 1)
    print(f"T={fit['origin']}: k={fit['k']:.3f} (SD of theta {fit['sd_theta']:.3f}), psi={fit['psi']:.3f}, "
          f"converged={fit['converged']}; weight on own history: median {np.median(weight):.3f}, "
          f"10-90% [{np.percentile(weight, 10):.3f}, {np.percentile(weight, 90):.3f}]")
