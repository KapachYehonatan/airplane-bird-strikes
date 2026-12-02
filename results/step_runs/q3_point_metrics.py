"""Point-prediction metrics (exploratory) of the Q3 current model, out-of-fold, with reference points."""
import lightgbm as lgb
import numpy as np
import pandas as pd
import patsy
from scipy import stats

from q3_step1_baselines import COST_COL, FORMULA, OUT, SEED, load_table



def metrics(y, pred):
    """MAE, RMSE, R2 (vs the mean of y), median absolute error and Spearman correlation."""
    err = y - pred
    return {"MAE": np.mean(np.abs(err)), "RMSE": np.sqrt(np.mean(err ** 2)),
            "R2": 1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2), "MedAE": np.median(np.abs(err)),
            "Spearman": stats.spearmanr(y, pred)[0]}


def boot(y, pred, groups, n_boot=2000, seed=SEED):
    """95% group-bootstrap CIs of MAE, RMSE and R2."""
    codes, uniques = pd.factorize(groups)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, len(uniques), len(uniques)), minlength=len(uniques))[codes]
        err = y - pred
        ybar = np.sum(w * y) / w.sum()
        out.append([np.sum(w * np.abs(err)) / w.sum(), np.sqrt(np.sum(w * err ** 2) / w.sum()),
                    1 - np.sum(w * err ** 2) / np.sum(w * (y - ybar) ** 2)])
    return np.percentile(out, [2.5, 97.5], axis=0)


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    df = load_table()
    folds = pd.read_parquet(OUT / "oof_predictions.parquet")["fold"].values
    rows = pd.read_parquet(OUT / "step2_rows.parquet")
    y, cost = df["log_cost"].values, df[COST_COL].values
    groups = df["group"].values

    # Reference predictions, all out-of-fold on the same folds
    preds = {"no-skill (fold mean)": np.empty(len(df)), "current model": rows["mu"].values}
    df["height_airborne"] = np.where(df["airborne"], df["height"], -1.0)
    feats = ["mass", "engine", "size_level", "struck", "phase_group", "height_airborne", "tod_level", "operator_type",
             "incident_year", "species", "aircraft", "operator", "num_engs", "incident_month", "sky", "precipitation",
             "faaregion", "warned"]
    X = df[feats].copy()
    for col in X.columns:
        X[col] = X[col].astype(str).astype("category") if X[col].dtype == object else X[col].astype(float)
    preds["LightGBM, all pre-strike features"] = np.empty(len(df))
    # Context only: damage level is post-outcome and excluded by the protocol
    preds["context: + damage level (not allowed)"] = np.empty(len(df))
    df_dmg = df.assign(damage_lvl=df["damage_level"].astype(str))
    for k in range(5):
        train, test = folds != k, folds == k
        preds["no-skill (fold mean)"][test] = y[train].mean()
        booster = lgb.train({"objective": "regression", "learning_rate": 0.03, "num_leaves": 15, "min_data_in_leaf": 30,
                             "feature_fraction": 0.8, "cat_smooth": 20, "seed": SEED, "deterministic": True, "verbose": -1},
                            lgb.Dataset(X[train], y[train]), num_boost_round=400)
        preds["LightGBM, all pre-strike features"][test] = booster.predict(X[test])
        formula = FORMULA + " + C(damage_lvl, Treatment('minor'))"
        y_tr, X_tr = patsy.dmatrices(formula, df_dmg[train])
        X_te = np.asarray(patsy.build_design_matrices([X_tr.design_info], df_dmg[test])[0])
        beta = np.linalg.lstsq(np.asarray(X_tr), np.asarray(y_tr).ravel(), rcond=None)[0]
        preds["context: + damage level (not allowed)"][test] = X_te @ beta

    print("== Log scale (log 2026 $), out-of-fold, 4,680 reports; 95% CIs over airport groups")
    table = {}
    for name, p in preds.items():
        m = metrics(y, p)
        ci = boot(y, p, groups) if name in ("no-skill (fold mean)", "current model") else None
        table[name] = m
        if ci is not None:
            print(f"{name}: MAE {m['MAE']:.3f} [{ci[0, 0]:.3f}, {ci[1, 0]:.3f}], RMSE {m['RMSE']:.3f} "
                  f"[{ci[0, 1]:.3f}, {ci[1, 1]:.3f}], R2 {m['R2']:.3f} [{ci[0, 2]:.3f}, {ci[1, 2]:.3f}]")
    print(pd.DataFrame(table).T.round(3).to_string())
    print(f"Typical multiplicative error of the current model: median exp(|log error|) = "
          f"{np.exp(table['current model']['MedAE']):.2f}x, mean-abs {np.exp(table['current model']['MAE']):.2f}x")
    err = np.abs(y - rows["mu"].values)
    print("Share of reports within a factor of 2 / 3 / 10:",
          [round(np.mean(err <= np.log(f)), 3) for f in (2, 3, 10)])

    print("\n== Dollar scale (expected cost = smearing mean), out-of-fold")
    dollar_pred = rows["dollar_emp"].values
    null_dollar = np.empty(len(df))
    for k in range(5):
        null_dollar[folds == k] = cost[folds != k].mean()
    dm = {"no-skill (fold mean cost)": metrics(cost, null_dollar), "current model": metrics(cost, dollar_pred)}
    print(pd.DataFrame(dm).T.round(3).to_string())
    big = cost >= np.quantile(cost, 0.99)
    print(f"Top 1% of costs hold {cost[big].sum() / cost.sum():.0%} of cost and "
          f"{np.sum((cost[big] - dollar_pred[big]) ** 2) / np.sum((cost - dollar_pred) ** 2):.0%} of the dollar SSE")
