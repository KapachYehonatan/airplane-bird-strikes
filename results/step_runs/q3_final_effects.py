"""Exploratory: cost multipliers of the final Q3 model (Step 5 I) from the full 1990-2023 fit (model-based REML SEs)."""
import numpy as np
import pandas as pd

from q3_step1_baselines import OUT, load_table
from q3_step3_models import fit_mixed
from q3_step5_interaction import FORMULA_I, add_interaction_columns

PHASES = ["approach/descent", "climb/departure", "en route/local", "unknown"]

if __name__ == "__main__":
    pd.set_option("display.width", 220)
    df = load_table()
    df["mass_class"] = df["mass"].replace({"4": "4-5", "5": "4-5"})
    df = add_interaction_columns(df)
    full = fit_mixed(df, FORMULA_I)
    beta, cov, cols = full["beta"], full["cov_beta"], full["columns"]
    print(f"tau aircraft {full['tau'][0]:.3f}, tau species {full['tau'][1]:.3f}, sigma {full['sigma']:.3f}, "
          f"converged {full['converged']}")

    se = np.sqrt(np.diag(cov))
    effects = pd.DataFrame({"multiplier": np.exp(beta), "ci_low": np.exp(beta - 1.96 * se),
                            "ci_high": np.exp(beta + 1.96 * se)}, index=cols)
    print(effects[[("phase" not in c) for c in cols]].round(3).to_string())

    # Phase effect within each mass class (vs ground in the same class) = main effect + interaction
    out = []
    for phase in PHASES:
        i_main = cols.index(f"C(phase_group, Treatment('ground'))[T.{phase}]")
        for c in ["1", "2", "3", "4-5"]:
            w = np.zeros(len(beta))
            w[i_main] = 1
            name = f"C(phase_mass, Treatment('ref'))[T.{phase}|{c}]"
            if name in cols:
                w[cols.index(name)] = 1
            est, s = w @ beta, np.sqrt(w @ cov @ w)
            n = int(((df["phase_group"] == phase) & (df["mass_class"] == c)).sum())
            out.append({"phase": phase, "class": c, "n": n, "multiplier_vs_ground": np.exp(est),
                        "ci_low": np.exp(est - 1.96 * s), "ci_high": np.exp(est + 1.96 * s)})
    print("\nPhase multiplier vs ground within mass class:")
    print(pd.DataFrame(out).round(3).to_string(index=False))

    # Predictive distribution per class: OOF residual SD and smearing factor
    rows = pd.read_parquet(OUT / "step5_rows.parquet").loc[df.index]
    resid = pd.Series(df["log_cost"].values - rows["mu_I"].values, index=df.index)
    print("\nOOF residual SD by class:", resid.groupby(df["mass_class"]).std().round(2).to_dict())
    print("Smearing factor mean(exp(r)) by class:", np.exp(resid).groupby(df["mass_class"]).mean().round(2).to_dict())
    print("Median predicted expected cost by class ($):",
          rows["dollar_I"].groupby(df["mass_class"]).median().round(-2).to_dict(),
          "| observed mean cost by class ($):", rows["cost"].groupby(df["mass_class"]).mean().round(-2).to_dict())
    print("Species effects, top / bottom (multiplier, reports):")
    n_sp = df["species"].value_counts()
    sp = pd.DataFrame({"multiplier": np.exp(full["effects"]["species"]), "reports": n_sp}).dropna()
    sp = sp[sp["reports"] >= 20].sort_values("multiplier")
    print(pd.concat([sp.head(5), sp.tail(5)]).round(2).to_string())
