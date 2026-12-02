"""Q3 Step 3: mixed model (A) and tuned CatBoost (B) vs the current model (plan approved 2026-12-02).

A: OLS fixed effects + crossed random intercepts for aircraft type and species, exact Gaussian REML.
B: CatBoost on every pre-strike feature, tuned by inner 3-fold GroupKFold inside each outer training fold.
Both use the class-specific (mass 1, 2, 3, 4-5) empirical distribution of inner-fold out-of-fold residuals.
"""
import sys
import time

import numpy as np
import pandas as pd
import patsy
from catboost import CatBoostRegressor
from scipy import linalg, optimize
from sklearn.model_selection import GroupKFold

from q3_step1_baselines import COST_COL, FORMULA, OUT, PROJECT, SEED, load_table
from q3_step2_empirical import bootstrap_counts, crps_empirical, fold_fit, group_sums, ratio_ci

sys.path.append(str(PROJECT))
from src.scoring import holm_adjust  # noqa: E402

N_BOOT, N_BOOT_SECONDARY = 10_000, 2_000
RE_COLS = ["aircraft", "species"]
CAT_FEATURES = ["mass", "engine", "size_level", "struck", "phase_group", "tod_level", "operator_type", "species",
                "aircraft", "engine_model", "operator", "sky", "precipitation", "faaregion", "warned"]
NUM_FEATURES = ["height_airborne", "incident_year", "num_engs", "incident_month"]
RESTRICTED_CAT = ["mass", "engine", "size_level", "struck", "phase_group", "tod_level", "operator_type", "species",
                  "aircraft", "era"]
RESTRICTED_NUM = ["height_airborne"]
GRID = [{"depth": d, "l2_leaf_reg": l2} for d in (4, 6, 8) for l2 in (3, 10)]


# ---------- Candidate A: crossed random intercepts, exact Gaussian REML ----------

def fit_mixed(train, formula=FORMULA):
    """REML fit of the fixed-effect formula plus random intercepts for aircraft type and species.

    Args:
        train: Training rows.

    Returns:
        Dict with design info, beta, random effects per level, variance parameters and Var(beta).
    """
    y_mat, X = patsy.dmatrices(formula, train)
    y, X_arr = np.asarray(y_mat).ravel(), np.asarray(X)
    levels = {col: pd.Index(train[col].unique()) for col in RE_COLS}
    Z = np.hstack([(train[col].values[:, None] == levels[col].values[None, :]).astype(float) for col in RE_COLS])
    sizes = [len(levels[col]) for col in RE_COLS]
    n, p = X_arr.shape
    ZtZ, ZtX, Zty, XtX, Xty = Z.T @ Z, Z.T @ X_arr, Z.T @ y, X_arr.T @ X_arr, X_arr.T @ y

    def solve(log_lambda):
        lam = np.repeat(np.exp(log_lambda), sizes)
        A = lam[:, None] * ZtZ * lam[None, :] + np.eye(len(lam))
        chol_A = linalg.cho_factor(A)
        B, c = lam[:, None] * ZtX, lam * Zty
        AiB, Aic = linalg.cho_solve(chol_A, B), linalg.cho_solve(chol_A, c)
        S = XtX - B.T @ AiB
        beta = np.linalg.solve(S, Xty - B.T @ Aic)
        u = Aic - AiB @ beta
        resid = y - X_arr @ beta - Z @ (lam * u)
        r2 = resid @ resid + u @ u
        logdet_A = 2 * np.sum(np.log(np.diag(chol_A[0])))
        deviance = logdet_A + np.linalg.slogdet(S)[1] + (n - p) * (1 + np.log(2 * np.pi * r2 / (n - p)))
        return deviance, beta, lam * u, r2 / (n - p), S

    best = optimize.minimize(lambda t: solve(t)[0], x0=np.log([0.2, 0.2]), method="Nelder-Mead",
                             options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": 400})
    _, beta, b, sigma2, S = solve(best.x)
    effects, start = {}, 0
    for col, size in zip(RE_COLS, sizes):
        effects[col] = pd.Series(b[start:start + size], index=levels[col])
        start += size
    return {"design_info": X.design_info, "columns": X.design_info.column_names, "beta": beta, "effects": effects,
            "sigma": np.sqrt(sigma2), "tau": np.exp(best.x) * np.sqrt(sigma2), "cov_beta": sigma2 * np.linalg.inv(S),
            "converged": best.success}


def predict_mixed(fit, data):
    """Mean prediction of the mixed model (unseen levels get effect 0)."""
    X = np.asarray(patsy.build_design_matrices([fit["design_info"]], data)[0])
    mu = X @ fit["beta"]
    for col in RE_COLS:
        mu = mu + data[col].map(fit["effects"][col]).fillna(0).values
    return mu


# ---------- Candidate B: CatBoost ----------

def catboost_frame(data, cat_cols, num_cols):
    """Feature frame for CatBoost: categorical columns as strings, numeric as float (NaN allowed)."""
    X = data[cat_cols].astype(str).copy()
    for col in num_cols:
        X[col] = data[col].astype(float)
    return X


def fit_catboost(train, params, iterations, cat_cols, num_cols, eval_data=None):
    """Fit CatBoost with given params; with eval_data, early stopping and the best iteration are used."""
    model = CatBoostRegressor(loss_function="RMSE", learning_rate=0.05, iterations=iterations, random_seed=SEED,
                              verbose=0, thread_count=-1, allow_writing_files=False, **params)
    X = catboost_frame(train, cat_cols, num_cols)
    if eval_data is None:
        model.fit(X, train["log_cost"].values, cat_features=cat_cols)
    else:
        model.fit(X, train["log_cost"].values, cat_features=cat_cols, use_best_model=True, early_stopping_rounds=100,
                  eval_set=(catboost_frame(eval_data, cat_cols, num_cols), eval_data["log_cost"].values))
    return model


def tune_catboost(train, inner, cat_cols, num_cols):
    """Inner-CV grid search; returns the best params, the iteration count and the grid results."""
    results = []
    for params in GRID:
        rmses, iters = [], []
        for inner_train_idx, inner_val_idx in inner:
            model = fit_catboost(train.iloc[inner_train_idx], params, 2000, cat_cols, num_cols,
                                 eval_data=train.iloc[inner_val_idx])
            pred = model.predict(catboost_frame(train.iloc[inner_val_idx], cat_cols, num_cols))
            rmses.append(np.sqrt(np.mean((train["log_cost"].values[inner_val_idx] - pred) ** 2)))
            iters.append(model.get_best_iteration() + 1)
        results.append({**params, "rmse": np.mean(rmses), "iterations": int(np.mean(iters))})
    results = pd.DataFrame(results)
    best = results.loc[results["rmse"].idxmin()]
    return {"depth": int(best["depth"]), "l2_leaf_reg": float(best["l2_leaf_reg"])}, int(best["iterations"]), results


# ---------- Shared: inner out-of-fold residual sets and scoring ----------

def inner_folds(train):
    """Inner 3-fold GroupKFold by airport within an outer training fold."""
    return list(GroupKFold(3, shuffle=True, random_state=SEED).split(train, groups=train["group"]))


def residual_sets_from(train, inner, fit_predict):
    """Class residual sets from inner-fold out-of-fold residuals of a model (fit_predict(train_part, val_part))."""
    resid = np.empty(len(train))
    for inner_train_idx, inner_val_idx in inner:
        part, val = train.iloc[inner_train_idx], train.iloc[inner_val_idx]
        resid[inner_val_idx] = val["log_cost"].values - fit_predict(part, val)
    return {c: resid[(train["mass_class"] == c).values] for c in train["mass_class"].unique()}


def score_rows(test, mu, sets, prefix):
    """Per-report CRPS, dollar mean (smearing) and 95% coverage with class residual sets."""
    out = pd.DataFrame(index=test.index)
    e = test["log_cost"].values - mu
    for c in test["mass_class"].unique():
        sel = (test["mass_class"] == c).values
        r = sets[c]
        low, high = np.quantile(r, [0.025, 0.975])
        out.loc[test.index[sel], f"crps_{prefix}"] = crps_empirical(e[sel], r)
        out.loc[test.index[sel], f"dollar_{prefix}"] = np.exp(mu[sel]) * np.mean(np.exp(r))
        out.loc[test.index[sel], f"cover_{prefix}"] = ((e[sel] >= low) & (e[sel] <= high)).astype(float)
    out[f"mu_{prefix}"] = mu
    return out


def ols_fit_predict(part, val):
    """OLS mean prediction (current model's mean)."""
    return fold_fit(part, val)[0]


def weighted_capture(pred, cost, w):
    """Normalised Gini and the share of cost in the top 10% / 20% of reports (weighted by bootstrap counts)."""
    def curve(order):
        cw, cc = np.cumsum(w[order]) / w.sum(), np.cumsum(w[order] * cost[order]) / np.sum(w * cost)
        return cw, cc
    cw, cc = curve(np.argsort(-pred))
    ow, oc = curve(np.argsort(-cost))
    gini = 2 * np.trapezoid(cc, cw) - 1
    gini_oracle = 2 * np.trapezoid(oc, ow) - 1
    top10, top20 = np.interp(0.1, cw, cc), np.interp(0.2, cw, cc)
    return gini / gini_oracle, top10, top20


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    start_time = time.time()
    df = load_table()
    folds = pd.read_parquet(OUT / "oof_predictions.parquet")["fold"].values
    current = pd.read_parquet(OUT / "step2_rows.parquet")
    df["mass_class"] = df["mass"].replace({"4": "4-5", "5": "4-5"})
    df["height_airborne"] = np.where(df["airborne"], df["height"], -1.0)
    df["engine_model"] = df["ema"].astype(str) + "-" + df["emo"].astype(str)
    df["num_engs"] = df["num_engs"].astype(float)
    df["warned"] = df["warned"].astype(str)

    rows, tuning, fits_a = [], [], []
    for k in range(5):
        train, test = df[folds != k], df[folds == k]
        inner = inner_folds(train)
        # Check 1: current mean with inner-OOF residual sets
        sets_cur = residual_sets_from(train, inner, ols_fit_predict)
        mu_cur = ols_fit_predict(train, test)
        fold_rows = score_rows(test, mu_cur, sets_cur, "cur_inner")
        # Candidate A
        fit_a = fit_mixed(train)
        fits_a.append(fit_a)
        sets_a = residual_sets_from(train, inner, lambda part, val: predict_mixed(fit_mixed(part), val))
        fold_rows = fold_rows.join(score_rows(test, predict_mixed(fit_a, test), sets_a, "A"))
        # Candidate B and its restricted version (check 3)
        for name, cat_cols, num_cols in [("B", CAT_FEATURES, NUM_FEATURES), ("B_restricted", RESTRICTED_CAT, RESTRICTED_NUM)]:
            params, n_iter, grid = tune_catboost(train, inner, cat_cols, num_cols)
            tuning.append(grid.assign(fold=k, model=name))
            model = fit_catboost(train, params, n_iter, cat_cols, num_cols)
            sets_b = residual_sets_from(train, inner, lambda part, val: fit_catboost(part, params, n_iter, cat_cols, num_cols)
                                        .predict(catboost_frame(val, cat_cols, num_cols)))
            fold_rows = fold_rows.join(score_rows(test, model.predict(catboost_frame(test, cat_cols, num_cols)), sets_b, name))
            print(f"fold {k} {name}: params {params}, iterations {n_iter} ({time.time() - start_time:.0f} s)", flush=True)
        print(f"fold {k} A: tau aircraft {fit_a['tau'][0]:.3f}, species {fit_a['tau'][1]:.3f}, sigma {fit_a['sigma']:.3f}, "
              f"converged {fit_a['converged']}", flush=True)
        rows.append(fold_rows)

    rows = pd.concat(rows).loc[df.index]
    for col in ["crps_emp", "dollar_emp", "cover95_emp", "mu"]:
        rows[col.replace("_emp", "_cur").replace("cover95", "cover").replace("mu", "mu_cur")] = current[col].values
    rows["cost"] = df[COST_COL].values
    rows.to_parquet(OUT / "step3_rows.parquet")
    pd.concat(tuning).to_csv(OUT / "step3_tuning.csv", index=False)

    y, cost = df["log_cost"].values, rows["cost"].values
    counts, codes = bootstrap_counts(df["group"].values, N_BOOT)
    n_groups = counts.shape[1]
    ones = group_sums(np.ones(len(df)), codes, n_groups)

    print("\n== Primary: CRPS vs current (paired bootstrap over airport groups, B = 10,000)")
    p_values, summary = [], {}
    for m in ["A", "B", "B_restricted", "cur_inner"]:
        d = rows[f"crps_{m}"].values - rows["crps_cur"].values
        draws = (counts @ group_sums(d, codes, n_groups)) / (counts @ ones)
        rel = (counts @ group_sums(d, codes, n_groups)) / (counts @ group_sums(rows["crps_cur"].values, codes, n_groups))
        p = 2 * min((draws >= 0).mean(), (draws <= 0).mean())
        summary[m] = (d.mean(), *np.percentile(draws, [2.5, 97.5]), d.mean() / rows["crps_cur"].mean(),
                      *np.percentile(rel, [2.5, 97.5]), p)
        if m in ("A", "B"):
            p_values.append(p)
    holm = holm_adjust(p_values)
    for m, vals in summary.items():
        extra = f", Holm p = {holm[['A', 'B'].index(m)]:.4f}" if m in ("A", "B") else " (check, not in the Holm family)"
        print(f"{m}: CRPS {rows[f'crps_{m}'].mean():.4f} vs current {rows['crps_cur'].mean():.4f}; diff {vals[0]:+.4f} "
              f"[{vals[1]:+.4f}, {vals[2]:+.4f}], {vals[3]:+.2%} [{vals[4]:+.2%}, {vals[5]:+.2%}], p = {vals[6]:.4f}{extra}")
    d_ab = rows["crps_B"].values - rows["crps_A"].values
    draws = (counts @ group_sums(d_ab, codes, n_groups)) / (counts @ ones)
    print(f"B - A (descriptive): {d_ab.mean():+.4f} [{np.percentile(draws, 2.5):+.4f}, {np.percentile(draws, 97.5):+.4f}], "
          f"{d_ab.mean() / rows['crps_A'].mean():+.2%}")

    print("\n== Secondary metrics (CIs from 2,000 group-bootstrap draws)")
    secondary = counts[:N_BOOT_SECONDARY]
    table = []
    for m in ["cur", "A", "B", "B_restricted"]:
        mu, dollar = rows[f"mu_{m}"].values, rows[f"dollar_{m}"].values
        err = y - mu
        gini, top10, top20 = weighted_capture(dollar, cost, np.ones(len(df)))
        draws = np.array([weighted_capture(dollar, cost, c[codes].astype(float)) for c in secondary[:N_BOOT_SECONDARY]])
        cal, cal_lo, cal_hi = ratio_ci(secondary, codes, dollar, cost)
        table.append({"model": m, "CRPS": rows[f"crps_{m}"].mean(), "RMSE": np.sqrt(np.mean(err ** 2)),
                      "MAE": np.mean(np.abs(err)), "R2": 1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2),
                      "Gini": f"{gini:.3f} [{np.percentile(draws[:, 0], 2.5):.3f}, {np.percentile(draws[:, 0], 97.5):.3f}]",
                      "top10": f"{top10:.3f} [{np.percentile(draws[:, 1], 2.5):.3f}, {np.percentile(draws[:, 1], 97.5):.3f}]",
                      "top20": round(top20, 3), "dollar_cal": f"{cal:.3f} [{cal_lo:.3f}, {cal_hi:.3f}]",
                      "cover95": rows[f"cover_{m}"].mean()})
    print(pd.DataFrame(table).set_index("model").round(4).to_string())
    for m in ["cur", "A", "B"]:
        g_diff = []
        for c in secondary[:500]:
            w = c[codes].astype(float)
            g_diff.append(weighted_capture(rows[f"dollar_{m}"].values, cost, w)[0]
                          - weighted_capture(rows["dollar_cur"].values, cost, w)[0])
        if m != "cur":
            print(f"Gini {m} - current: {np.mean(g_diff):+.3f} [{np.percentile(g_diff, 2.5):+.3f}, {np.percentile(g_diff, 97.5):+.3f}] (500 draws)")

    print("\n== Dollar calibration by mass class and by predicted decile")
    for m in ["cur", "A", "B"]:
        by_class = {c: ratio_ci(secondary, codes, rows[f"dollar_{m}"].values * (df["mass_class"] == c).values,
                                cost * (df["mass_class"] == c).values) for c in ["1", "2", "3", "4-5"]}
        print(f"{m} by class:", {c: f"{v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]" for c, v in by_class.items()})
        decile = pd.qcut(rows[f"dollar_{m}"], 10, labels=False).values
        dec = pd.Series(rows[f"dollar_{m}"].values).groupby(decile).sum() / pd.Series(cost).groupby(decile).sum()
        print(f"{m} by predicted decile:", dec.round(2).tolist())

    print("\n== Check 2: by operator type (dollar calibration; Gini within type)")
    for m in ["cur", "A", "B"]:
        out = {}
        for t in df["operator_type"].unique():
            sel = (df["operator_type"] == t).values
            out[t] = f"cal {rows[f'dollar_{m}'].values[sel].sum() / cost[sel].sum():.2f}, Gini " \
                     f"{weighted_capture(rows[f'dollar_{m}'].values[sel], cost[sel], np.ones(sel.sum()))[0]:.2f}"
        print(m, out)

    print("\n== Candidate A: variance components and effects (fold fits; full fit below)")
    full = fit_mixed(df)
    print(f"Full fit: tau aircraft {full['tau'][0]:.3f}, tau species {full['tau'][1]:.3f}, sigma {full['sigma']:.3f}, "
          f"converged {full['converged']}")
    se = np.sqrt(np.diag(full["cov_beta"]))
    fixed = pd.DataFrame({"multiplier": np.exp(full["beta"]), "ci_low": np.exp(full["beta"] - 1.96 * se),
                          "ci_high": np.exp(full["beta"] + 1.96 * se)}, index=full["columns"])
    print(fixed.round(3).to_string())
    fixed.to_csv(OUT / "step3_mixed_fixed_effects.csv")
    for col in RE_COLS:
        n_reports = df[col].value_counts()
        eff = pd.DataFrame({"multiplier": np.exp(full["effects"][col]), "reports": n_reports}).dropna()
        eff = eff.sort_values("multiplier")
        print(f"\n{col}: lowest and highest effects (multiplier, reports)")
        print(pd.concat([eff.head(6), eff.tail(6)]).round(2).to_string())
        eff.to_csv(OUT / f"step3_mixed_{col}_effects.csv")
    print(f"\nTotal time {time.time() - start_time:.0f} s")
