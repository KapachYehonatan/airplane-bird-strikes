"""Q2 Step 2: logistic model + species random intercept (variational Bayes), same grouped folds as Step 1."""
import sys
import time

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.metrics import average_precision_score, roc_auc_score
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

ROOT = "C:/Projects/bird-strike-risk"
OUT = "C:/Users/Yonatan/AppData/Local/Temp/claude/9919beaa12ed540b/cfe40b98-1fce-44d0-96d4-670cc1e7c8b4/scratchpad"
sys.path.insert(0, ROOT)
sys.path.insert(0, OUT)
from q2_step1_baselines import FORMULA, add_design, calibration_slope, log_loss_rows
from src.damage_data import build_damage_table


def fit_species_model(train):
    """Variational-Bayes logistic GLMM with a species random intercept; returns fit, fixed design info, species effects."""
    model = BinomialBayesMixedGLM.from_formula(FORMULA, {"species": "0 + C(species)"}, train, vcp_p=1, fe_p=10)
    result = model.fit_vb()
    design_info = patsy.dmatrices(FORMULA, train, return_type="dataframe")[1].design_info
    assert list(design_info.column_names) == list(model.exog_names)
    names = [name[len("C(species)["):-1] for name in model.vc_names]
    effects = pd.DataFrame({"mean": result.vc_mean, "sd": result.vc_sd}, index=names)
    return result, design_info, effects


def predict(result, design_info, effects, data):
    """Fixed effects plus the species effect (0 for species unseen in training)."""
    X = patsy.build_design_matrices([design_info], data, return_type="dataframe")[0]
    linear = X.to_numpy() @ result.fe_mean + data["species"].map(effects["mean"]).fillna(0.0).to_numpy()
    return 1 / (1 + np.exp(-linear))


if __name__ == "__main__":
    df = add_design(build_damage_table(pd.read_parquet(f"{ROOT}/data/processed/strikes_clean.parquet"), []))
    step1 = pd.read_parquet(f"{OUT}/q2_step1_oof.parquet")
    assert (step1["index_nr"].to_numpy() == df["index_nr"].to_numpy()).all()
    folds, y = step1["fold"].to_numpy(), df["damage"].to_numpy()
    p_logit = step1["p_logit"].to_numpy()

    p_species, fold_info = np.empty(len(df)), []
    for k in range(5):
        start = time.time()
        train, test = folds != k, folds == k
        result, design_info, effects = fit_species_model(df[train])
        p_species[test] = predict(result, design_info, effects, df[test])
        unseen = ~df.loc[test, "species"].isin(effects.index)
        fold_info.append({"fold": k, "tau": float(np.exp(result.vcp_mean[0])), "species": len(effects),
                          "converged": result.optim_retvals["success"], "test_reports_unseen_species": int(unseen.sum())})
        print(fold_info[-1], f"({time.time() - start:.0f}s)", flush=True)
    pd.DataFrame(fold_info).to_csv(f"{OUT}/q2_step2_folds.csv", index=False)
    oof = step1.assign(p_species=p_species, species=df["species"].to_numpy(), month=df["incident_month"].to_numpy())
    oof.to_parquet(f"{OUT}/q2_step2_oof.parquet")

    # Primary: paired bootstrap over airport groups (B = 10,000, seed 42), same scheme as Step 1
    ll_logit, ll_species = log_loss_rows(y, p_logit), log_loss_rows(y, p_species)
    ll_noskill = log_loss_rows(y, step1["p_noskill"].to_numpy())
    codes, groups = pd.factorize(oof["group"])
    G = len(groups)
    group_n = np.bincount(codes, minlength=G)
    group_diff = np.bincount(codes, weights=ll_species - ll_logit, minlength=G)
    rng = np.random.default_rng(42)
    draws = {"diff": [], "rel": [], "auc": [], "pr_auc": [], "skill": [], "calibration": []}
    for b in range(10_000):
        counts = np.bincount(rng.integers(0, G, G), minlength=G)
        w = counts[codes].astype(float)
        keep = w > 0
        draws["diff"].append((counts * group_diff).sum() / (counts * group_n).sum())
        base = np.average(ll_logit[keep], weights=w[keep])
        cand = np.average(ll_species[keep], weights=w[keep])
        draws["rel"].append(cand / base - 1)
        draws["auc"].append(roc_auc_score(y[keep], p_species[keep], sample_weight=w[keep]))
        draws["pr_auc"].append(average_precision_score(y[keep], p_species[keep], sample_weight=w[keep]))
        draws["skill"].append(1 - cand / np.average(ll_noskill[keep], weights=w[keep]))
        draws["calibration"].append(np.sum(w[keep] * y[keep]) / np.sum(w[keep] * p_species[keep]))
        if b % 2500 == 0:
            print("bootstrap", b, flush=True)
    draws = {k: np.array(v) for k, v in draws.items()}
    ci = lambda x: np.percentile(x, [2.5, 97.5]).round(4).tolist()
    p_value = min(1.0, 2 * min((draws["diff"] <= 0).mean(), (draws["diff"] >= 0).mean()))
    print("\n== Primary (out-of-fold, per report)")
    print(f"log loss: logistic {ll_logit.mean():.4f}, species {ll_species.mean():.4f}; difference "
          f"{ll_species.mean() - ll_logit.mean():.4f} {ci(draws['diff'])}, relative {100 * (ll_species.mean() / ll_logit.mean() - 1):.2f}% "
          f"{[round(100 * v, 2) for v in ci(draws['rel'])]}, p = {p_value:.4f}")
    print(f"species model: AUC {roc_auc_score(y, p_species):.4f} {ci(draws['auc'])}, PR-AUC "
          f"{average_precision_score(y, p_species):.4f} {ci(draws['pr_auc'])}, log-loss skill "
          f"{1 - ll_species.mean() / ll_noskill.mean():.4f} {ci(draws['skill'])}, calibration {y.sum() / p_species.sum():.4f} "
          f"{ci(draws['calibration'])}, slope {calibration_slope(y, p_species):.3f}")
    print(f"logistic: AUC {roc_auc_score(y, p_logit):.4f}, PR-AUC {average_precision_score(y, p_logit):.4f}")

    print("\n== Check 2: did it fix the diagnosed failures?")
    for name, p in [("logistic", p_logit), ("species", p_species)]:
        g = oof.assign(p=p).groupby("species").agg(obs=("damage", "sum"), pred=("p", "sum"), n=("damage", "size"),
                                                   var=("p", lambda s: (s * (1 - s)).sum()))
        g = g[g["n"] >= 30]
        by_month = oof.assign(p=p).groupby("month")
        by_size = oof.assign(p=p).groupby("size_level")
        print(f"{name}: species chi2/df {((g['obs'] - g['pred']) ** 2 / g['var']).sum() / len(g):.2f}; obs/pred by month "
              f"{(by_month['damage'].sum() / by_month['p'].sum()).round(3).to_dict()}; by size "
              f"{(by_size['damage'].sum() / by_size['p'].sum()).round(3).to_dict()}")
    decile = pd.qcut(p_species, 10, labels=False)
    print("species model by decile (pred, obs):",
          oof.assign(p=p_species, d=decile).groupby("d").agg(pred=("p", "mean"), obs=("damage", "mean")).round(4).to_dict("list"))

    print("\n== Checks 1 and 3: full 2016-2025 fit")
    result, design_info, effects = fit_species_model(df)
    print(f"tau {np.exp(result.vcp_mean[0]):.3f}; converged {result.optim_retvals['success']}")
    counts = df["species"].value_counts()
    effects["n"] = counts.reindex(effects.index).fillna(0).astype(int)
    effects["damaging"] = df.groupby("species")["damage"].sum().reindex(effects.index).fillna(0).astype(int)
    effects["size"] = df.groupby("species")["size_level"].agg(lambda s: s.mode().iat[0]).reindex(effects.index)
    # Shrinkage weight: species estimate relative to its raw deviation from the fixed-effects prediction
    fixed_only = predict(result, design_info, effects.assign(mean=0.0), df)
    raw = df.assign(p=fixed_only).groupby("species").agg(obs=("damage", "sum"), pred=("p", "sum"))
    effects["raw_log_ratio"] = np.log((raw["obs"] + 0.5) / (raw["pred"] + 0.5)).reindex(effects.index)
    effects["OR_vs_size_class"] = np.exp(effects["mean"])
    effects["low"] = np.exp(effects["mean"] - 1.96 * effects["sd"])
    effects["high"] = np.exp(effects["mean"] + 1.96 * effects["sd"])
    effects.to_csv(f"{OUT}/q2_step2_species_effects.csv")
    big = effects[effects["n"] >= 30].sort_values("mean")
    cols = ["size", "n", "damaging", "OR_vs_size_class", "low", "high"]
    print("Highest-risk species (n >= 30):\n", big.tail(10)[cols].iloc[::-1].round(2).to_string())
    print("Lowest-risk species (n >= 30):\n", big.head(10)[cols].round(2).to_string())
    weight = (big["mean"] / big["raw_log_ratio"]).replace([np.inf, -np.inf], np.nan)
    print("shrinkage weight (estimate / raw log ratio), species with n >= 30 and |raw| > 0.2: quantiles",
          weight[big["raw_log_ratio"].abs() > 0.2].quantile([.1, .5, .9]).round(2).tolist())
    step1_fit = smf.glm(FORMULA, data=df, family=sm.families.Binomial()).fit()
    compare = pd.DataFrame({"OR_step1": np.exp(step1_fit.params), "OR_species_model": np.exp(result.fe_mean)},
                           index=step1_fit.params.index)
    print("\nFixed effects, Step 1 vs species model:\n", compare.round(2).to_string())
