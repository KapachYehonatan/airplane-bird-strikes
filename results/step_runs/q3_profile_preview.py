"""Exploratory preview of the client output: expected repair cost by strike profile (final model I, 1990-2023 fit).

Profile = animal size (small / medium / large) x flight phase (4 known groups) x aircraft mass class. A profile's
expected cost is the mean model-expected cost of the costed reports in it (their own aircraft types, species, operators),
at the 2016-23 era level. 95% CIs: airport-group bootstrap with refit (B = 200). Also: the single-strike 80% range,
and the descriptive damage rate per profile (Q2 table, 2016-23) to turn cost per damaging strike into cost per strike.
"""
import numpy as np
import pandas as pd

from q3_step1_baselines import OUT, PROJECT, SEED, load_table
from q3_step3_models import fit_mixed, predict_mixed
from q3_step5_interaction import FORMULA_I, add_interaction_columns
from src.damage_data import build_damage_table  # noqa: E402 (project path set by q3_step1_baselines)
from src.damage_model import add_model_columns as add_damage_columns
from src.filters import drop_holdout

N_BOOT = 200
SIZES = ["Small", "Medium", "Large"]
PHASES = ["ground", "climb/departure", "approach/descent", "en route/local"]
CLASSES = ["1", "2", "3", "4-5"]


def expected_cost(fit, data, smear):
    """Model-expected repair cost per report at the 2016-23 era level."""
    mu = predict_mixed(fit, data.assign(era="2016-23"))
    return np.exp(mu) * smear[data["mass_class"]].values


def profile_means(data, values):
    """Mean of values per size x phase x class profile (known sizes and phases only)."""
    keep = data["size_level"].isin(SIZES) & data["phase_group"].isin(PHASES)
    return pd.Series(values[keep.values]).groupby(
        [data.loc[keep, "size_level"].values, data.loc[keep, "phase_group"].values, data.loc[keep, "mass_class"].values]).mean()


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 100)
    rng = np.random.default_rng(SEED)
    df = load_table()
    df["mass_class"] = df["mass"].replace({"4": "4-5", "5": "4-5"})
    df = add_interaction_columns(df)
    resid = df["log_cost"].values - pd.read_parquet(OUT / "step5_rows.parquet").loc[df.index, "mu_I"].values
    smear = pd.Series(np.exp(resid)).groupby(df["mass_class"].values).mean()

    fit = fit_mixed(df, FORMULA_I)
    pred = expected_cost(fit, df, smear)
    point = profile_means(df, pred)
    keep = df["size_level"].isin(SIZES) & df["phase_group"].isin(PHASES)
    keys = [df.loc[keep, c].values for c in ["size_level", "phase_group", "mass_class"]]
    n = pd.Series(1, index=df.index[keep]).groupby(keys).sum()
    observed = pd.Series(df.loc[keep, "cost_repairs_infl_adj"].values).groupby(keys).mean()

    # Single-strike 10/50/90% quantiles: mixture over the profile's reports of exp(mu_i + r), r from the class residuals
    mu_now = np.log(pred) - np.log(smear[df["mass_class"]].values)
    quant = {}
    for key, idx in pd.Series(np.arange(len(df))[keep.values]).groupby(keys):
        cls = key[2]
        draws = mu_now[idx.values][rng.integers(0, len(idx), 20_000)] + rng.choice(resid[(df["mass_class"] == cls).values], 20_000)
        quant[key] = np.exp(np.percentile(draws, [10, 50, 90]))

    # Airport-group bootstrap with refit
    groups = df["group"].unique()
    boot = []
    for b in range(N_BOOT if not (OUT / 'profile_boot.parquet').exists() else 0):
        take = rng.choice(groups, len(groups))
        counts = pd.Series(take).value_counts()
        rep = df["group"].map(counts).fillna(0).astype(int).values
        rows = np.repeat(np.arange(len(df)), rep)
        sample = df.iloc[rows].reset_index(drop=True)
        smear_b = pd.Series(np.exp(resid[rows])).groupby(sample["mass_class"].values).mean()
        boot.append(profile_means(sample, expected_cost(fit_mixed(sample, FORMULA_I), sample, smear_b)))
        if (b + 1) % 50 == 0:
            print(f"bootstrap {b + 1}", flush=True)
    if boot:
        boot = pd.concat(boot, axis=1)
        boot.columns = boot.columns.astype(str)
        boot.index.names = ["size_level", "phase_group", "mass_class"]
        boot.to_parquet(OUT / "profile_boot.parquet")
    boot = pd.read_parquet(OUT / "profile_boot.parquet")

    # Damage rate per profile, airplane strikes 2016-23 with known damage (Q2 table, descriptive)
    filter_log = []
    strikes = drop_holdout(pd.read_parquet(PROJECT / "data/processed/strikes_clean.parquet"), filter_log)
    dmg = add_damage_columns(build_damage_table(strikes, filter_log))
    dmg = dmg[dmg["incident_year"].between(2016, 2023)]
    dmg["mass_class"] = dmg["mass_level"].replace("Unknown", "4").replace({"4": "4-5", "5": "4-5"})
    dmg_keep = dmg["size_level"].isin(SIZES) & dmg["phase_group"].isin(PHASES)
    dmg_rate = dmg[dmg_keep].groupby(["size_level", "phase_group", "mass_class"])["damage"].agg(["mean", "size"])

    table = pd.DataFrame({"n_costed": n, "expected_cost": point, "ci_low": boot.quantile(0.025, axis=1),
                          "ci_high": boot.quantile(0.975, axis=1), "observed_mean": observed})
    table[["strike_p10", "strike_median", "strike_p90"]] = pd.DataFrame(quant).T
    table.index.names = ["size_level", "phase_group", "mass_class"]
    table = table.join(dmg_rate.rename(columns={"mean": "damage_rate", "size": "n_strikes_2016_23"}))
    table["cost_per_strike"] = table["expected_cost"] * table["damage_rate"]
    table.index.names = ["size", "phase", "mass_class"]
    table.to_csv(OUT / "profile_preview.csv")
    money = ["expected_cost", "ci_low", "ci_high", "observed_mean", "strike_p10", "strike_median", "strike_p90",
             "cost_per_strike"]
    show = table.copy()
    show[money] = (show[money] / 1000).round(0)
    show["damage_rate"] = show["damage_rate"].round(3)
    print("\n($ thousands, 2026 dollars)")
    print(show.to_string())
    print("\nSmearing by class:", smear.round(2).to_dict())
