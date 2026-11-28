"""Generic Q2 step runner: logistic GLMM (variational Bayes) with any random intercepts, scored on the Step 1 folds."""
import sys
import time

import numpy as np
import pandas as pd
import patsy
from sklearn.metrics import average_precision_score, roc_auc_score
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

ROOT = "C:/Projects/bird-strike-risk"
OUT = "C:/Users/Yonatan/AppData/Local/Temp/claude/9919beaa12ed540b/cfe40b98-1fce-44d0-96d4-670cc1e7c8b4/scratchpad"
sys.path.insert(0, ROOT)
sys.path.insert(0, OUT)
from q2_step1_baselines import FORMULA, add_design, calibration_slope, log_loss_rows
from src.damage_data import build_damage_table


def load_data():
    """Q2 table with design columns, Step 1 folds, and extra columns used by later steps."""
    df = add_design(build_damage_table(pd.read_parquet(f"{ROOT}/data/processed/strikes_clean.parquet"), []))
    step1 = pd.read_parquet(f"{OUT}/q2_step1_oof.parquet")
    assert (step1["index_nr"].to_numpy() == df["index_nr"].to_numpy()).all()
    df["fold"] = step1["fold"].to_numpy()
    df["p_noskill"] = step1["p_noskill"].to_numpy()
    df["operator_group"] = df["operator"].fillna("MISSING")
    df["month_level"] = df["incident_month"].astype(str)
    return df


def fit(train, formula, random):
    """Fit the GLMM. random: {name: column}. Returns result, design info and {column: Series of effect means/sds}."""
    vc = {name: f"0 + C({column})" for name, column in random.items()}
    model = BinomialBayesMixedGLM.from_formula(formula, vc, train, vcp_p=1, fe_p=10)
    result = model.fit_vb()
    design_info = patsy.dmatrices(formula, train, return_type="dataframe")[1].design_info
    assert list(design_info.column_names) == list(model.exog_names)
    effects = {}
    for column in random.values():
        prefix = f"C({column})["
        idx = [i for i, n in enumerate(model.vc_names) if n.startswith(prefix)]
        effects[column] = pd.DataFrame({"mean": result.vc_mean[idx], "sd": result.vc_sd[idx]},
                                       index=[model.vc_names[i][len(prefix):-1] for i in idx])
    taus = dict(zip(model.vcp_names, np.exp(result.vcp_mean)))
    return result, design_info, effects, taus


def predict(result, design_info, effects, data):
    """Fixed effects plus every random effect (0 for levels unseen in training)."""
    X = patsy.build_design_matrices([design_info], data, return_type="dataframe")[0]
    linear = X.to_numpy() @ result.fe_mean
    for column, eff in effects.items():
        linear = linear + data[column].map(eff["mean"]).fillna(0.0).to_numpy()
    return 1 / (1 + np.exp(-linear))


def cross_validate(df, formula, random, label):
    """Out-of-fold predictions on the Step 1 folds."""
    p = np.empty(len(df))
    info = []
    for k in range(5):
        start = time.time()
        train, test = df["fold"] != k, df["fold"] == k
        result, design_info, effects, taus = fit(df[train], formula, random)
        p[test] = predict(result, design_info, effects, df[test])
        info.append({"fold": k, **{f"tau_{n}": round(float(t), 3) for n, t in taus.items()},
                     "converged": result.optim_retvals["success"]})
        print(label, info[-1], f"({time.time() - start:.0f}s)", flush=True)
    return p, pd.DataFrame(info)


def compare(df, p_new, p_ref, n_boot=10_000, n_boot_auc=2_000, seed=42):
    """Paired bootstrap over airport groups: log-loss difference (new - ref) and CIs for the new model's metrics."""
    y = df["damage"].to_numpy()
    ll_new, ll_ref, ll_ns = log_loss_rows(y, p_new), log_loss_rows(y, p_ref), log_loss_rows(y, df["p_noskill"].to_numpy())
    codes, groups = pd.factorize(df["group"])
    G = len(groups)
    n = np.bincount(codes, minlength=G)
    d = np.bincount(codes, weights=ll_new - ll_ref, minlength=G)
    ref = np.bincount(codes, weights=ll_ref, minlength=G)
    rng = np.random.default_rng(seed)
    diff, rel, auc, prauc, cal = [], [], [], [], []
    for b in range(n_boot):
        c = np.bincount(rng.integers(0, G, G), minlength=G)
        diff.append((c * d).sum() / (c * n).sum())
        rel.append((c * d).sum() / (c * ref).sum())
        if b < n_boot_auc:
            w = c[codes].astype(float)
            keep = w > 0
            auc.append(roc_auc_score(y[keep], p_new[keep], sample_weight=w[keep]))
            prauc.append(average_precision_score(y[keep], p_new[keep], sample_weight=w[keep]))
            cal.append(np.sum(w[keep] * y[keep]) / np.sum(w[keep] * p_new[keep]))
    ci = lambda x: [round(float(v), 4) for v in np.percentile(x, [2.5, 97.5])]
    diff = np.array(diff)
    return {"log_loss_ref": round(ll_ref.mean(), 4), "log_loss_new": round(ll_new.mean(), 4),
            "diff": round(ll_new.mean() - ll_ref.mean(), 4), "diff_ci": ci(diff),
            "rel_pct": round(100 * (ll_new.mean() / ll_ref.mean() - 1), 2), "rel_ci_pct": [round(100 * v, 2) for v in ci(rel)],
            "p": round(min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean())), 4),
            "skill_new": round(1 - ll_new.mean() / ll_ns.mean(), 4),
            "auc_new": round(roc_auc_score(y, p_new), 4), "auc_ci": ci(auc), "auc_ref": round(roc_auc_score(y, p_ref), 4),
            "pr_auc_new": round(average_precision_score(y, p_new), 4), "pr_auc_ci": ci(prauc),
            "pr_auc_ref": round(average_precision_score(y, p_ref), 4),
            "calibration_new": round(y.sum() / p_new.sum(), 4), "calibration_ci": ci(cal),
            "slope_new": round(calibration_slope(y, p_new), 3)}


def calibration_table(df, p, columns):
    out = {}
    for col in columns:
        g = df.assign(p=p).groupby(col)
        out[col] = (g["damage"].sum() / g["p"].sum()).round(3).to_dict()
    return out
