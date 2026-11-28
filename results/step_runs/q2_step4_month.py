"""Q2 Step 4: operator model + month (fixed effect)."""
import numpy as np
import pandas as pd

from q2_glmm import OUT, FORMULA, calibration_table, compare, cross_validate, fit, load_data

FORMULA_MONTH = FORMULA + " + C(month_level, Treatment('1'))"

if __name__ == "__main__":
    df = load_data()
    ref = pd.read_parquet(f"{OUT}/q2_step3_oof.parquet")["p_new"].to_numpy()
    random = {"species": "species", "operator": "operator_group"}
    p_new, folds = cross_validate(df, FORMULA_MONTH, random, "month")
    df.assign(p_ref=ref, p_new=p_new)[["index_nr", "fold", "group", "damage", "p_ref", "p_new"]].to_parquet(
        f"{OUT}/q2_step4_oof.parquet")
    print("\n== Primary\n", compare(df, p_new, ref))
    print("\n== Calibration by month")
    for name, p in [("operator model", ref), ("+ month", p_new)]:
        print(name, calibration_table(df, p, ["incident_month", "size_level"]))
    print("\n== Full fit: month odds ratios (vs January)")
    result, design_info, effects, taus = fit(df, FORMULA_MONTH, random)
    fe = pd.Series(np.exp(result.fe_mean), index=design_info.column_names)
    print(fe[fe.index.str.contains("month")].round(2).to_string())
    print("other fixed effects:\n", fe[~fe.index.str.contains("month|year")].round(2).to_string())
