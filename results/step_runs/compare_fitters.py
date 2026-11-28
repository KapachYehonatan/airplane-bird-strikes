"""Compare fitters for the final Q2 model on one fold: VB-BFGS (current), VB-L-BFGS-B, Laplace PIRLS."""
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "C:/Projects/bird-strike-risk")
from laplace_glmm import fit_laplace, predict_laplace
from src.damage_data import build_damage_table
from src.damage_model import FORMULA, RANDOM, add_model_columns, assign_folds, fit_glmm, log_loss_rows, predict_glmm
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

OUT = "C:/Users/Yonatan/AppData/Local/Temp/claude/9919beaa12ed540b/cfe40b98-1fce-44d0-96d4-670cc1e7c8b4/scratchpad"

if __name__ == "__main__":
    folds_to_run = [int(k) for k in sys.argv[1:]] or [0]
    df = add_model_columns(build_damage_table(pd.read_parquet("C:/Projects/bird-strike-risk/data/processed/strikes_clean.parquet"), []))
    df["fold"] = assign_folds(df)
    stored = pd.read_parquet(f"{OUT}/q2_step4_oof.parquet")
    assert (stored["index_nr"].to_numpy() == df["index_nr"].to_numpy()).all()
    y = df["damage"].to_numpy()
    rows, preds = [], {}
    for k in folds_to_run:
        train, test = df["fold"] != k, df["fold"] == k
        p_vb = stored.loc[test.to_numpy(), "p_new"].to_numpy()
        start = time.time()
        lap = fit_laplace(df[train], FORMULA, RANDOM)
        t_lap = time.time() - start
        p_lap = predict_laplace(lap, df[test])
        rows.append({"fold": k, "fitter": "Laplace", "seconds": round(t_lap), "taus": {n: round(float(v), 3) for n, v in lap["taus"].items()},
                     "log_loss": log_loss_rows(y[test], p_lap).mean(), "vb_log_loss": log_loss_rows(y[test], p_vb).mean(),
                     "max_abs_dp_vs_vb": np.abs(p_lap - p_vb).max(), "mean_abs_dp_vs_vb": np.abs(p_lap - p_vb).mean(),
                     "evaluations": lap["evaluations"]})
        print(rows[-1], flush=True)
        preds[k] = p_lap
        if False:
            start = time.time()
            vb = fit_glmm(df[train]) if False else None
            components = {name: f"0 + C({column})" for name, column in RANDOM.items()}
            model = BinomialBayesMixedGLM.from_formula(FORMULA, components, df[train], vcp_p=1, fe_p=10)
            res = model.fit_vb(fit_method="L-BFGS-B")
            t_lb = time.time() - start
            import patsy
            design_info = patsy.dmatrices(FORMULA, df[train], return_type="dataframe")[1].design_info
            effects = {}
            for column in RANDOM.values():
                prefix = f"C({column})["
                idx = [i for i, n in enumerate(model.vc_names) if n.startswith(prefix)]
                effects[column] = pd.DataFrame({"mean": res.vc_mean[idx]}, index=[model.vc_names[i][len(prefix):-1] for i in idx])
            p_lb = predict_glmm({"result": res, "design_info": design_info, "effects": effects}, df[test])
            print({"fold": k, "fitter": "VB L-BFGS-B", "seconds": round(t_lb), "success": res.optim_retvals["success"],
                   "taus": dict(zip(model.vcp_names, np.round(np.exp(res.vcp_mean), 3))),
                   "log_loss": log_loss_rows(y[test], p_lb).mean(), "max_abs_dp_vs_vb": np.abs(p_lb - p_vb).max()}, flush=True)
            fe = pd.DataFrame({"OR_laplace": np.exp(lap["beta"]), "OR_vb_lbfgs": np.exp(res.fe_mean)}, index=lap["beta"].index)
            print(fe.round(3).to_string(), flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/compare_fitters_{'_'.join(map(str, folds_to_run))}.csv", index=False)
    pd.to_pickle(preds, f"{OUT}/laplace_preds_{'_'.join(map(str, folds_to_run))}.pkl")
