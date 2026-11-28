"""Q2 Step 3: species model + operator random intercept."""
import numpy as np
import pandas as pd

from q2_glmm import OUT, FORMULA, calibration_table, compare, cross_validate, fit, load_data

if __name__ == "__main__":
    df = load_data()
    ref = pd.read_parquet(f"{OUT}/q2_step2_oof.parquet")["p_species"].to_numpy()
    random = {"species": "species", "operator": "operator_group"}
    p_new, folds = cross_validate(df, FORMULA, random, "operator")
    df.assign(p_ref=ref, p_new=p_new)[["index_nr", "fold", "group", "damage", "p_ref", "p_new"]].to_parquet(
        f"{OUT}/q2_step3_oof.parquet")
    print("\n== Primary\n", compare(df, p_new, ref))
    print("\n== Check 2: calibration")
    for name, p in [("species model", ref), ("+ operator", p_new)]:
        print(name, calibration_table(df, p, ["size_level", "mass_level", "incident_year"]))
    print("\n== Checks 1 and 3: full fit")
    result, design_info, effects, taus = fit(df, FORMULA, random)
    print("taus", {k: round(float(v), 3) for k, v in taus.items()}, "converged", result.optim_retvals["success"])
    op = effects["operator_group"].assign(n=df["operator_group"].value_counts())
    op = op[op["n"] >= 300].sort_values("mean")
    op["OR"] = np.exp(op["mean"])
    print("operators (n >= 300) lowest:\n", op.head(6)[["n", "OR"]].round(2).to_string())
    print("highest:\n", op.tail(6)[["n", "OR"]].round(2).to_string())
    ref_fit_fe = pd.read_csv(f"{OUT}/q2_step2_fixed.csv", index_col=0)["OR"] if False else None
    print("fixed-effect ORs:\n", pd.Series(np.exp(result.fe_mean), index=design_info.column_names).round(2).to_string())
