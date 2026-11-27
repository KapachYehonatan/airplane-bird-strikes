"""Diagnostics report for EB (exploratory): headroom, bias/variance, calibration, residual structure, stability."""
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

OUT = "C:/Users/Yonatan/AppData/Local/Temp/claude/9919beaa12ed540b/cfe40b98-1fce-44d0-96d4-670cc1e7c8b4/scratchpad"
sys.path.insert(0, OUT)
from diag_eb import load_table
from step1_baselines import poisson_deviance

rng = np.random.default_rng(42)
oof = pd.read_parquet(f"{OUT}/diag_oof.parquet")
gbm = pd.read_parquet(f"{OUT}/diag_gbm.parquet")
fits = pd.read_pickle(f"{OUT}/step1_fits.pkl")
ay = load_table()

# Attach features known at the origin T and the exposure ratio n_{T+1} / n_T
at_t = ay.rename(columns={"year": "origin"})[["locid", "origin", "total_operations", "air_carrier_share",
                                              "air_taxi_share", "military_share", "local_share", "elevation_ft",
                                              "flyway", "area"]]
nxt = ay.rename(columns={"year": "test_year", "total_operations": "ops_next"})[["locid", "test_year", "ops_next"]]
d = oof.merge(at_t, on=["locid", "origin"]).merge(nxt, on=["locid", "test_year"]).merge(gbm, on=["locid", "test_year"])
d["deviance"] = [poisson_deviance(y, m) for y, m in zip(d.y, d["mean"])]
d["deviance_gbm"] = [poisson_deviance(y, m) for y, m in zip(d.y, d.mu_gbm)]
d["log_ops_change"] = np.log(d.ops_next / d.total_operations)
d["recency"] = np.log((d.y_last + 0.5) / (d.theta * d.expected_last + 0.5))
d["log_ops"] = np.log(d.total_operations)
d["log_elevation"] = np.log(d.elevation_ft.clip(lower=1))
d["size_quartile"] = d.groupby("origin").total_operations.transform(lambda s: pd.qcut(s, 4, labels=False) + 1)
airports = np.sort(d.locid.unique())
idx = rng.integers(0, len(airports), size=(10_000, len(airports)))


def boot_ci(per_airport):
    draws = per_airport.loc[airports].to_numpy()[idx].mean(1)
    return np.percentile(draws, [2.5, 97.5])


print("== 1. Headroom (mean per airport-year)")
print(f"EB CRPS realised {d.crps.mean():.3f} | EB's own expected CRPS {d.expected_crps.mean():.3f}")
print(f"Noise floor, mean known, NB(psi) year noise: {d.floor_nb.mean():.3f}; Poisson year noise: {d.floor_poisson.mean():.3f}")
print(f"Share of EB CRPS above the NB floor: {(d.crps.mean() - d.floor_nb.mean()) / d.crps.mean():.1%}")
diff = (d.deviance_gbm - d.deviance).groupby(d.locid).sum() / d.origin.nunique()
print(f"Deviance: EB {d.deviance.mean():.3f}, LightGBM {d.deviance_gbm.mean():.3f}; "
      f"LightGBM - EB {diff.mean():.3f} [{boot_ci(diff)[0]:.3f}, {boot_ci(diff)[1]:.3f}]")
print(f"Calibration obs/forecast: EB {d.y.sum() / d['mean'].sum():.3f}, LightGBM {d.y.sum() / d.mu_gbm.sum():.3f}")

print("\n== 2. Bias vs variance")
train_dev = pd.read_csv(f"{OUT}/diag_train_dev.csv", index_col=0).iloc[:, 0]
cv_dev = d.groupby("origin").deviance.mean()
print(pd.DataFrame({"train_deviance": train_dev, "cv_deviance": cv_dev}).round(3).to_string())
curve = pd.read_csv(f"{OUT}/diag_window_curve.csv")
print(curve.pivot(index="window", columns="test_year", values="crps").round(3).to_string())
print(curve.pivot(index="window", columns="test_year", values="calibration").round(3).to_string())

print("\n== 3. Calibration and intervals")
dec = pd.qcut(d["mean"], 10, labels=False)
cal = d.groupby(dec).agg(mean_forecast=("mean", "mean"), obs=("y", "sum"), pred=("mean", "sum"),
                         cov95=("cov95", "mean"))
cal["obs_over_pred"] = cal.pop("obs") / cal.pop("pred")
print(cal.round(3).to_string())
groups = pd.factorize(d.locid)[0]
slope = smf.glm("y ~ np.log(mean)", data=d, family=sm.families.Poisson()).fit(
    cov_type="cluster", cov_kwds={"groups": groups})
print(f"Calibration slope (Poisson, log y on log forecast): {slope.params.iloc[1]:.3f} "
      f"[{slope.conf_int().iloc[1, 0]:.3f}, {slope.conf_int().iloc[1, 1]:.3f}]")
print("Coverage 50/80/95%:", d[["cov50", "cov80", "cov95"]].mean().round(3).to_dict())
pit_hist = np.histogram(d.pit, bins=10, range=(0, 1))[0] / len(d)
print("PIT deciles (ideal 0.100 each):", pit_hist.round(3).tolist())
print(f"PIT below 0.025: {(d.pit < 0.025).mean():.3f}; above 0.975: {(d.pit > 0.975).mean():.3f}")
for seg in ["size_quartile", "area", "flyway", "test_year"]:
    g = d.groupby(seg).agg(n=("y", "size"), cov95=("cov95", "mean"), crps=("crps", "mean"),
                           obs=("y", "sum"), pred=("mean", "sum"))
    g["calibration"] = g.pop("obs") / g.pop("pred")
    print(f"\nby {seg}:\n{g.round(3).to_string()}")
disp = d.assign(z2=(d.y - d["mean"]) ** 2 / d["var"]).groupby(dec).z2.mean()
print("\nDispersion check, mean (y - forecast)^2 / predictive variance by forecast decile (ideal 1):",
      disp.round(2).tolist())

print("\n== 4. Residual structure: one term at a time added to log(forecast) as offset (Poisson, cluster by airport)")
base = smf.glm("y ~ 1", data=d, family=sm.families.Poisson(), offset=np.log(d["mean"])).fit()
rows = []
terms = {"test year (national level)": "C(test_year)", "traffic change n_T+1 / n_T (log)": "log_ops_change",
         "recency: last year vs airport estimate (log)": "recency", "traffic size (log ops)": "log_ops",
         "air-carrier share": "air_carrier_share", "local share": "local_share", "air-taxi share": "air_taxi_share",
         "military share": "military_share", "flyway": "C(flyway)", "area": "C(area)", "elevation (log)": "log_elevation"}
for name, term in terms.items():
    model = smf.glm(f"y ~ {term}", data=d, family=sm.families.Poisson(), offset=np.log(d["mean"])).fit(
        cov_type="cluster", cov_kwds={"groups": groups})
    reduction = (base.deviance - model.deviance) / base.deviance
    row = {"term": name, "deviance_reduction_pct": 100 * reduction, "df": model.df_model}
    if model.df_model == 1:
        col = model.params.index[1]
        sd = d[term].std()
        row.update({"effect_per_sd": np.exp(model.params[col] * sd),
                    "ci_low": np.exp(model.conf_int().loc[col, 0] * sd),
                    "ci_high": np.exp(model.conf_int().loc[col, 1] * sd), "coef": model.params[col]})
    rows.append(row)
print(pd.DataFrame(rows).sort_values("deviance_reduction_pct", ascending=False).round(3).to_string(index=False))
print("\nMean log(obs/forecast) by test year:",
      d.groupby("test_year").apply(lambda g: np.log(g.y.sum() / g["mean"].sum())).round(3).to_dict())
q = pd.qcut(d.log_ops_change, 5, labels=False)
print("Obs/forecast by quintile of traffic change:",
      d.groupby(q).apply(lambda g: (g.log_ops_change.mean().round(3), round(g.y.sum() / g["mean"].sum(), 3))).tolist())
q = pd.qcut(d.recency, 5, labels=False)
print("Obs/forecast by quintile of recency:",
      d.groupby(q).apply(lambda g: (g.recency.mean().round(3), round(g.y.sum() / g["mean"].sum(), 3))).tolist())

print("\n== 5. Stability and influence")
for f in fits:
    print(f"T={f['origin']}: k={f['k']:.3f} psi={f['psi']:.2f}")
share = d.groupby("locid").crps.sum().sort_values(ascending=False)
print(f"Share of total CRPS from the top 10 airports: {share.head(10).sum() / share.sum():.1%}; top 52: "
      f"{share.head(52).sum() / share.sum():.1%}")
print("Top 10 by CRPS contribution:", (share.head(10) / share.sum()).round(3).to_dict())
print("IWA rank:", list(share.index).index("IWA") + 1, "share", round(share["IWA"] / share.sum(), 4))
