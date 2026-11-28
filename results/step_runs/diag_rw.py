"""Diagnostics (exploratory) of the random-walk EB (Q1 current best), Step 3 out-of-fold predictions only."""
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

OUT = "C:/Users/Yonatan/AppData/Local/Temp/claude/9919beaa12ed540b/cfe40b98-1fce-44d0-96d4-670cc1e7c8b4/scratchpad"
sys.path.insert(0, OUT)
from diag_eb import load_table
from step1_baselines import nb_logpmf, poisson_deviance
from step3_rw import GRID, fold_inputs, kernel, initial_mass

rng = np.random.default_rng(42)
rw = pd.read_parquet(f"{OUT}/step3_oof.parquet")
fits = pd.read_csv(f"{OUT}/step3_fits.csv").set_index("origin")
gbm = pd.read_parquet(f"{OUT}/diag_gbm.parquet")
ay = load_table()
y_wide = ay.pivot(index="locid", columns="year", values="strikes")
n_wide = ay.pivot(index="locid", columns="year", values="total_operations").astype(float)

# Features known at T, exposure ratio, size quartile
at_t = ay.rename(columns={"year": "origin"})[["locid", "origin", "total_operations", "air_carrier_share",
                                              "air_taxi_share", "military_share", "local_share", "elevation_ft",
                                              "flyway", "area"]]
nxt = ay.rename(columns={"year": "test_year", "total_operations": "ops_next"})[["locid", "test_year", "ops_next"]]
d = rw.merge(at_t, on=["locid", "origin"]).merge(nxt, on=["locid", "test_year"]).merge(gbm, on=["locid", "test_year"])
d["deviance"] = [poisson_deviance(y, m) for y, m in zip(d.y, d["mean"])]
d["deviance_gbm"] = [poisson_deviance(y, m) for y, m in zip(d.y, d.mu_gbm)]
d["log_ops_change"] = np.log(d.ops_next / d.total_operations)
d["recency"] = np.log((d.y_last + 0.5) / (d.theta * d.expected_last + 0.5))
d["log_ops"] = np.log(d.total_operations)
d["log_elevation"] = np.log(d.elevation_ft.clip(lower=1))
d["size_quartile"] = d.groupby("origin").total_operations.transform(lambda s: pd.qcut(s, 4, labels=False) + 1)
airports = np.sort(d.locid.unique())
idx = rng.integers(0, len(airports), size=(10_000, len(airports)))


def floors(mean, psi):
    """Expected CRPS if the mean were known exactly: NB(psi) year noise and Poisson noise."""
    upper = int(mean + 12 * np.sqrt(mean + mean ** 2 / psi) + 20)
    m = np.arange(upper + 1)
    nb_cdf = np.cumsum(np.exp(nb_logpmf(m, mean, psi)))
    pois_cdf = stats.poisson.cdf(m, mean)
    return np.sum(nb_cdf * (1 - nb_cdf)), np.sum(pois_cdf * (1 - pois_cdf))


fl = np.array([floors(m, fits.loc[o, "psi"]) for m, o in zip(d["mean"], d.origin)])
d["floor_nb"], d["floor_poisson"] = fl[:, 0], fl[:, 1]

print("== 1. Headroom (mean per airport-year)")
print(f"CRPS {d.crps.mean():.3f}; floor if the mean were known: NB(psi) {d.floor_nb.mean():.3f}, "
      f"Poisson {d.floor_poisson.mean():.3f}; share above the NB floor {(d.crps.mean() - d.floor_nb.mean()) / d.crps.mean():.1%}")
diff = (d.deviance_gbm - d.deviance).groupby(d.locid).sum().loc[airports].to_numpy()[idx].mean(1) / 5
print(f"Deviance: RW {d.deviance.mean():.3f}, LightGBM {d.deviance_gbm.mean():.3f}; LightGBM - RW "
      f"{(d.deviance_gbm - d.deviance).mean():.3f} [{np.percentile(diff, 2.5):.3f}, {np.percentile(diff, 97.5):.3f}]")

print("\n== 2. Bias vs variance: one-step-ahead deviance inside the training years vs CV")
for origin in fits.index:
    y, expected = fold_inputs(y_wide, n_wide, origin)
    k, psi, sigma = fits.loc[origin, ["k", "psi", "sigma"]]
    trans = kernel(sigma)
    mass = np.tile(initial_mass(k), (y.shape[0], 1))
    devs = []
    for t in range(y.shape[1]):
        if t > 0:
            mass = mass @ trans
            mean = (mass @ GRID) * expected[:, t]
            devs += [poisson_deviance(a, b) for a, b in zip(y[:, t], mean)]
        log_joint = np.log(mass + 1e-300) + nb_logpmf(y[:, t:t + 1], expected[:, t:t + 1] * GRID[None, :], psi)
        mass = np.exp(log_joint - log_joint.max(1, keepdims=True))
        mass /= mass.sum(1, keepdims=True)
    print(f"T={origin}: in-sample one-step deviance {np.mean(devs):.3f} | CV deviance "
          f"{d.loc[d.origin == origin, 'deviance'].mean():.3f}")

print("\n== 3. Calibration and intervals")
dec = pd.qcut(d["mean"], 10, labels=False)
g = d.groupby(dec)
print(pd.DataFrame({"mean_forecast": g["mean"].mean(), "obs_over_pred": g.y.sum() / g["mean"].sum(),
                    "cov95": g.cov95.mean(), "z2": g.apply(lambda x: ((x.y - x["mean"]) ** 2 / x["var"]).mean())})
      .round(3).to_string())
groups = pd.factorize(d.locid)[0]
slope = smf.glm("y ~ np.log(mean)", data=d, family=sm.families.Poisson()).fit(cov_type="cluster",
                                                                               cov_kwds={"groups": groups})
print(f"Calibration slope {slope.params.iloc[1]:.3f} [{slope.conf_int().iloc[1, 0]:.3f}, {slope.conf_int().iloc[1, 1]:.3f}]")
print("PIT deciles:", (np.histogram(d.pit, bins=10, range=(0, 1))[0] / len(d)).round(3).tolist(),
      f"| below 0.025 {(d.pit < 0.025).mean():.3f}, above 0.975 {(d.pit > 0.975).mean():.3f}")
for seg in ["area", "flyway", "test_year"]:
    s = d.groupby(seg)
    print(f"\nby {seg}:\n" + pd.DataFrame({"n": s.size(), "cov95": s.cov95.mean(), "crps": s.crps.mean(),
                                         "calibration": s.y.sum() / s["mean"].sum()}).round(3).to_string())

print("\n== Lowest forecast decile: who is under-forecast?")
low = d[dec == 0]
print(f"n {len(low)}, mean forecast {low['mean'].mean():.2f}, mean observed {low.y.mean():.2f}, "
      f"share with y_last == 0 {(low.y_last == 0).mean():.2f}, share of all-zero next year {(low.y == 0).mean():.2f}")
for name, mask in [("y_last == 0", low.y_last == 0), ("y_last > 0", low.y_last > 0)]:
    print(f"  {name}: n {mask.sum()}, obs/forecast {low.y[mask].sum() / low['mean'][mask].sum():.3f}")
print(f"  share of total CRPS in the lowest decile: {low.crps.sum() / d.crps.sum():.1%}")

print("\n== 4. Residual structure: one term at a time on log(forecast) as offset (Poisson, cluster by airport)")
base = smf.glm("y ~ 1", data=d, family=sm.families.Poisson(), offset=np.log(d["mean"])).fit()
rows = []
terms = {"test year (national level)": "C(test_year)", "traffic change (log)": "log_ops_change",
         "recency (last year vs filtered estimate)": "recency", "traffic size (log ops)": "log_ops",
         "air-carrier share": "air_carrier_share", "local share": "local_share", "air-taxi share": "air_taxi_share",
         "military share": "military_share", "flyway": "C(flyway)", "area": "C(area)", "elevation (log)": "log_elevation"}
for name, term in terms.items():
    m = smf.glm(f"y ~ {term}", data=d, family=sm.families.Poisson(), offset=np.log(d["mean"])).fit(
        cov_type="cluster", cov_kwds={"groups": groups})
    row = {"term": name, "deviance_reduction_pct": 100 * (base.deviance - m.deviance) / base.deviance}
    if m.df_model == 1:
        col, sd = m.params.index[1], d[term].std()
        row.update({"effect_per_sd": np.exp(m.params[col] * sd), "ci_low": np.exp(m.conf_int().loc[col, 0] * sd),
                    "ci_high": np.exp(m.conf_int().loc[col, 1] * sd)})
    rows.append(row)
print(pd.DataFrame(rows).sort_values("deviance_reduction_pct", ascending=False).round(3).to_string(index=False))
print("log(obs/forecast) by test year:", d.groupby("test_year").apply(lambda x: np.log(x.y.sum() / x["mean"].sum())).round(3).to_dict())

print("\n== 5. Stability and influence")
print(fits[["k", "psi", "sigma"]].round(3).to_string())
share = d.groupby("locid").crps.sum().sort_values(ascending=False)
print(f"Top 10 airports' share of total CRPS: {share.head(10).sum() / share.sum():.1%}; top:",
      (share.head(6) / share.sum()).round(3).to_dict())
