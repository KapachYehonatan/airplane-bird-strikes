"""Exploratory: how predictable is total reported repair cost per year, month and airport-year (1990-2023, OOF)?

Severity only: the set of costed strikes is taken as known, so the intervals are a lower bound on the uncertainty of a
real forecast (which must also predict how many costed strikes happen).
"""
import numpy as np
import pandas as pd

from q3_diag_step2 import residual_sets
from q3_step1_baselines import COST_COL, OUT, SEED, load_table

N_SIM = 4000


def simulate_costs(df, folds, fold_data, n_sim=N_SIM, seed=SEED):
    """Draws of each report's cost from its out-of-fold predictive distribution (n_reports x n_sim)."""
    rng = np.random.default_rng(seed)
    draws = np.empty((len(df), n_sim))
    pos = pd.Series(np.arange(len(df)), index=df.index)
    for train, test, mu, _, _, test_key, sets in fold_data:
        for key in np.unique(test_key):
            sel = test_key == key
            r = sets[key]
            rows = pos[test.index[sel]].values
            draws[rows] = np.exp(mu[sel][:, None] + rng.choice(r, size=(sel.sum(), n_sim)))
    return draws


def aggregate_report(df, draws, keys, label, min_reports=1):
    """Per period total: observed, predicted mean, 90% interval, coverage, and concentration in the largest report."""
    cost = df[COST_COL].values
    out = []
    for key, idx in df.groupby(keys).indices.items():
        if len(idx) < min_reports:
            continue
        sims = draws[idx].sum(axis=0)
        low, high = np.percentile(sims, [5, 95])
        out.append({"key": key, "n": len(idx), "observed": cost[idx].sum(), "pred_mean": sims.mean(),
                    "low": low, "high": high, "max_share": cost[idx].max() / cost[idx].sum()})
    t = pd.DataFrame(out)
    t["covered"] = (t["observed"] >= t["low"]) & (t["observed"] <= t["high"])
    t["width_rel"] = (t["high"] - t["low"]) / t["pred_mean"]
    t["abs_pct_err"] = np.abs(t["observed"] / t["pred_mean"] - 1)
    print(f"\n== {label}: {len(t)} periods, median {t['n'].median():.0f} costed reports each")
    print(f"  Observed total: median ${t['observed'].median() / 1e6:.2f}M, CV across periods {t['observed'].std() / t['observed'].mean():.2f}")
    print(f"  Largest single report's share of the period total: median {t['max_share'].median():.0%}, "
          f"> 50% in {np.mean(t['max_share'] > 0.5):.0%} of periods")
    print(f"  Sum observed / sum predicted: {t['observed'].sum() / t['pred_mean'].sum():.3f}")
    print(f"  |observed / predicted - 1|: median {t['abs_pct_err'].median():.0%}, 75th pct {t['abs_pct_err'].quantile(0.75):.0%}")
    print(f"  90% interval: median width {t['width_rel'].median():.1f}x the predicted mean "
          f"(e.g. ${t['low'].median() / 1e6:.2f}M to ${t['high'].median() / 1e6:.2f}M); coverage {t['covered'].mean():.2f}")
    print(f"  Observed below the predicted median-period? share of periods with observed < predicted mean: "
          f"{np.mean(t['observed'] < t['pred_mean']):.2f}")
    return t


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    df = load_table()
    folds = pd.read_parquet(OUT / "oof_predictions.parquet")["fold"].values
    df["mass_class"] = df["mass"].replace({"4": "4-5", "5": "4-5"})
    fold_data = residual_sets(df, folds, ["mass_class"])
    draws = simulate_costs(df, folds, fold_data)
    rows = pd.read_parquet(OUT / "step2_rows.parquet")
    print(f"Check: simulated mean / smearing mean = {draws.mean(axis=1).sum() / rows['dollar_emp'].sum():.3f}")

    year = aggregate_report(df, draws, "incident_year", "National, per year")
    print(year[["key", "n", "observed", "pred_mean", "low", "high", "max_share"]].assign(
        observed=lambda t: (t["observed"] / 1e6).round(1), pred_mean=lambda t: (t["pred_mean"] / 1e6).round(1),
        low=lambda t: (t["low"] / 1e6).round(1), high=lambda t: (t["high"] / 1e6).round(1),
        max_share=lambda t: t["max_share"].round(2)).tail(10).to_string(index=False))
    aggregate_report(df, draws, ["incident_year", "incident_month"], "National, per month")
    aggregate_report(df, draws, ["airport_id", "incident_year"], "Airport-years with >= 1 costed report")
    top = df["airport_id"].value_counts().head(10).index
    aggregate_report(df[df["airport_id"].isin(top)], draws[df["airport_id"].isin(top).values],
                     ["airport_id", "incident_year"], "Airport-years, 10 airports with most costed reports")
    per_airport = df.groupby("airport_id").size()
    print(f"\nCosted reports per airport-year over 1990-2023: airports with any {len(per_airport)}, "
          f"mean per airport-year among them {per_airport.mean() / 34:.2f}; "
          f"top airport {per_airport.idxmax()} {per_airport.max() / 34:.1f} a year")
    print(f"Airport-years with a costed report: {df.groupby(['airport_id', 'incident_year']).ngroups} "
          f"of {len(per_airport) * 34} possible ({df.groupby(['airport_id', 'incident_year']).ngroups / (len(per_airport) * 34):.0%})")
