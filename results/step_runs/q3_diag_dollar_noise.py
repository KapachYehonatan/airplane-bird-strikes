"""Diagnostics (exploratory): how far can segment dollar calibration deviate from 1 by tail sampling alone?

If model I were exactly right (log cost = OOF mean + a draw from its class residual distribution), the ratio
sum(predicted mean) / sum(observed cost) in a segment of a few hundred reports would still vary, and its median is
above 1 because the sample mean of a heavy-tailed cost usually misses the rare largest events. Simulate that
distribution per segment and compare the observed ratio with it.
"""
import numpy as np
import pandas as pd

from q3_step1_baselines import OUT, SEED, load_table

N_SIM = 2_000

if __name__ == "__main__":
    pd.set_option("display.width", 220)
    df = load_table()
    df["mass_class"] = df["mass"].replace({"4": "4-5", "5": "4-5"})
    rows = pd.read_parquet(OUT / "step5_rows.parquet").loc[df.index]
    mu, dollar, cost = rows["mu_I"].values, rows["dollar_I"].values, rows["cost"].values
    resid = df["log_cost"].values - mu
    rng = np.random.default_rng(SEED)

    # Simulated costs: each report's mean plus a residual drawn from its mass class's OOF residuals
    sim_cost = np.empty((N_SIM, len(df)))
    for c in df["mass_class"].unique():
        sel = (df["mass_class"] == c).values
        pool = resid[sel]
        sim_cost[:, sel] = np.exp(mu[sel] + rng.choice(pool, size=(N_SIM, sel.sum())))
    # Expected-cost prediction consistent with the simulation (smearing with the same residuals)
    smear = pd.Series(np.exp(resid)).groupby(df["mass_class"].values).mean()
    pred = np.exp(mu) * smear[df["mass_class"]].values

    decile = pd.qcut(dollar, 10, labels=False)
    segments = {"overall": pd.Series("all", index=df.index), "phase": df["phase_group"], "mass class": df["mass_class"],
                "operator type": df["operator_type"], "size": df["size_level"],
                "phase x class": df["phase_group"] + " | " + df["mass_class"],
                "predicted decile": pd.Series(decile, index=df.index).astype(str)}
    out = []
    for name, seg in segments.items():
        for level in sorted(seg.unique()):
            mask = (seg == level).values
            if mask.sum() < 50:
                continue
            sim_ratio = pred[mask].sum() / sim_cost[:, mask].sum(axis=1)
            obs = dollar[mask].sum() / cost[mask].sum()
            obs_pred = pred[mask].sum() / cost[mask].sum()
            p = 2 * min(np.mean(sim_ratio >= obs_pred), np.mean(sim_ratio <= obs_pred))
            out.append({"segment": name, "level": level, "n": int(mask.sum()), "observed_cal": round(obs, 2),
                        "sim_median": np.median(sim_ratio), "sim_2.5%": np.percentile(sim_ratio, 2.5),
                        "sim_97.5%": np.percentile(sim_ratio, 97.5), "p_sim": p})
    table = pd.DataFrame(out).round(3)
    print(table.to_string(index=False))
    fam = table[table["segment"].isin(["phase", "mass class", "operator type", "phase x class"])]
    print(f"\nSegments with p_sim < 0.05: {(fam['p_sim'] < 0.05).sum()} of {len(fam)} (phase, class, operator, cells)")
    from statsmodels.stats.multitest import multipletests
    reject = multipletests(fam["p_sim"].clip(lower=1 / N_SIM), method="fdr_bh", alpha=0.05)[0]
    print("BH (q < 0.05) rejections:", fam.loc[reject, ["segment", "level", "observed_cal", "p_sim"]].to_string(index=False))
