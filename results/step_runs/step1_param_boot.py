"""Bootstrap over airports (B = 200, seed 42) of the EB estimates k and psi, last fold (fit 2016-2022)."""
import sys

import numpy as np
import pandas as pd

OUT = "C:/Users/Yonatan/AppData/Local/Temp/claude/9919beaa12ed540b/cfe40b98-1fce-44d0-96d4-670cc1e7c8b4/scratchpad"
sys.path.insert(0, OUT)
sys.path.insert(0, "C:/Projects/bird-strike-risk")
from step1_baselines import fit_eb
from src.airport_year import build_airport_year, load_airport_attributes
from src.filters import drop_holdout

if __name__ == "__main__":
    log = []
    strikes = drop_holdout(pd.read_parquet("C:/Projects/bird-strike-risk/data/processed/strikes_clean.parquet",
                                           columns=["raw_row_id", "incident_year", "airport_id"]), log)
    traffic = drop_holdout(pd.read_parquet("C:/Projects/bird-strike-risk/data/processed/atads_airport_year.parquet"),
                           log, year_col="year")
    ay = build_airport_year(strikes, traffic, load_airport_attributes(), range(2016, 2024), log)
    years = list(range(2016, 2023))
    y = ay.pivot(index="locid", columns="year", values="strikes")[years].to_numpy(float)
    n = ay.pivot(index="locid", columns="year", values="total_operations")[years].to_numpy(float)
    rng = np.random.default_rng(42)
    draws = []
    for b in range(200):
        ix = rng.integers(0, len(y), len(y))
        rate = y[ix].sum(0) / n[ix].sum(0)  # national rate recomputed on the resample
        k, psi, _, result = fit_eb(y[ix], n[ix] * rate)
        draws.append((k, psi, result.success))
        if b % 20 == 0:
            print(b, round(k, 3), round(psi, 3), flush=True)
    pd.DataFrame(draws, columns=["k", "psi", "converged"]).to_csv(f"{OUT}/step1_param_boot.csv", index=False)
    print("done")
