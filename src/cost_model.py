"""Q3 cost model: repair cost of an airplane strike report with a reported repair cost.

Final model (Q3 Step 5): log repair cost ~ fixed effects (aircraft mass class, engine type, animal size, number struck,
flight phase, airborne height band, time of day, operator type, era) + flight phase x mass class interaction + crossed
random intercepts for aircraft type and species, fitted by exact Gaussian REML (see fit_mixed).
Predictive distribution of a report: its mean plus the empirical distribution of inner-fold out-of-fold residuals of its
mass class (1, 2, 3, 4-5); expected dollar cost by smearing within the class.
"""
import numpy as np
import pandas as pd
import patsy
from scipy import linalg, optimize, stats
from sklearn.model_selection import GroupKFold

from src.damage_model import add_model_columns

SEED = 42
FIXED_TERMS = [
    "C(mass, Treatment('4'))",
    "C(engine, Treatment('jet'))",
    "C(size_level, Treatment('Small'))",
    "C(struck, Treatment('1'))",
    "C(phase_group, Treatment('ground'))",
    "C(height_band, Treatment('0-100'))",
    "C(tod_level, Treatment('Day'))",
    "C(operator_type, Treatment('airline/other'))",
    "C(era, Treatment('1990-99'))",
]
BASE_FORMULA = "log_cost ~ " + " + ".join(FIXED_TERMS)
FORMULA = BASE_FORMULA + " + C(phase_mass, Treatment('ref'))"
RANDOM = ["aircraft", "species"]
MASS_CLASSES = ["1", "2", "3", "4-5"]
LEVELS = [0.5, 0.8, 0.95]


def add_cost_model_columns(df):
    """Add the model terms to the Q3 cost table (levels fixed in the Q3 Step 1 and Step 5 plans).

    Rare unknown mass and number struck are pooled into the modal level; years from 2016 on (including the holdout)
    share the last era, so a forecast carries the latest era's level forward.

    Args:
        df: Q3 table from src/cost_data.py::build_cost_table.

    Returns:
        Copy of df with the Q2 model columns plus mass, engine, struck, era, mass_class and phase_mass.
    """
    df = add_model_columns(df)
    df["mass"] = df["mass_level"].replace("Unknown", "4")
    df["engine"] = df["type_eng"].map({"A": "piston", "C": "turboprop"}).fillna("jet")
    df["struck"] = df["struck_level"].replace("Unknown", "1")
    df["era"] = pd.cut(df["incident_year"], [1989, 1999, 2009, 2015, np.inf],
                       labels=["1990-99", "2000-09", "2010-15", "2016+"]).astype(str)
    df["mass_class"] = df["mass"].replace({"4": "4-5", "5": "4-5"})
    # Interaction cells; ground phase and class 4-5 are the reference
    is_ref = df["phase_group"].eq("ground") | df["mass_class"].eq("4-5")
    df["phase_mass"] = (df["phase_group"] + "|" + df["mass_class"]).where(~is_ref, "ref")
    return df


def assign_folds(df, n_splits=5, seed=SEED):
    """Fold number per report, grouped by airport (reports without an airport are their own groups)."""
    folds = np.empty(len(df), dtype=int)
    splitter = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for k, (_, test_idx) in enumerate(splitter.split(df, groups=df["group"])):
        folds[test_idx] = k
    return folds


def fit_mixed(train, formula=FORMULA, random=RANDOM):
    """Exact REML fit of a Gaussian linear model with crossed random intercepts.

    Profiles beta and sigma out of the REML deviance (penalized least squares, as in lme4) and optimizes the log ratios
    tau / sigma with Nelder-Mead.

    Args:
        train: Training rows with the formula's columns and the random-effect columns.
        formula: Patsy formula of the outcome and fixed effects.
        random: Columns with one random intercept per level.

    Returns:
        Dict with design_info, columns, beta, effects (Series of random effects per column), sigma, tau, cov_beta
        (model-based) and converged.
    """
    y_mat, X = patsy.dmatrices(formula, train)
    y, X_arr = np.asarray(y_mat).ravel(), np.asarray(X)
    levels = {col: pd.Index(train[col].unique()) for col in random}
    Z = np.hstack([(train[col].values[:, None] == levels[col].values[None, :]).astype(float) for col in random])
    sizes = [len(levels[col]) for col in random]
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

    best = optimize.minimize(lambda t: solve(t)[0], x0=np.log([0.2] * len(random)), method="Nelder-Mead",
                             options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": 400})
    _, beta, b, sigma2, S = solve(best.x)
    effects, start = {}, 0
    for col, size in zip(random, sizes):
        effects[col] = pd.Series(b[start:start + size], index=levels[col])
        start += size
    return {"design_info": X.design_info, "columns": X.design_info.column_names, "beta": beta, "effects": effects,
            "sigma": np.sqrt(sigma2), "tau": np.exp(best.x) * np.sqrt(sigma2), "cov_beta": sigma2 * np.linalg.inv(S),
            "converged": best.success}


def predict_mixed(fit, data):
    """Mean log cost: fixed effects plus the random effects of known levels (unseen levels get 0)."""
    X = np.asarray(patsy.build_design_matrices([fit["design_info"]], data)[0])
    mu = X @ fit["beta"]
    for col, effects in fit["effects"].items():
        mu = mu + data[col].map(effects).fillna(0).values
    return mu


def inner_residuals(train, formula=FORMULA, seed=SEED):
    """Out-of-fold residuals of each training report from an inner 3-fold GroupKFold by airport."""
    resid = np.empty(len(train))
    for part_idx, val_idx in GroupKFold(3, shuffle=True, random_state=seed).split(train, groups=train["group"]):
        part, val = train.iloc[part_idx], train.iloc[val_idx]
        resid[val_idx] = val["log_cost"].values - predict_mixed(fit_mixed(part, formula), val)
    return resid


def crps_empirical(errors, residuals):
    """Exact CRPS of the empirical distribution of `residuals` at each value of `errors` (same scale), per error."""
    r = np.sort(residuals)
    n = len(r)
    prefix = np.concatenate([[0.0], np.cumsum(r)])
    k = np.searchsorted(r, errors)
    abs_sum = errors * k - prefix[k] + (prefix[n] - prefix[k]) - errors * (n - k)
    spread = 2 * np.sum(r * (2 * np.arange(1, n + 1) - n - 1)) / (2 * n ** 2)
    return abs_sum / n - spread


def crps_gaussian(y, mu, sigma):
    """CRPS of N(mu, sigma^2) at y (closed form), per observation; used for the no-skill comparator."""
    z = (y - mu) / sigma
    return sigma * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))


def score_predictive(test, mu, train, resid):
    """Per-report scores of the predictive distribution mu + class residuals.

    Args:
        test: Rows to score (log_cost, mass_class).
        mu: Mean log cost of the test rows.
        train: Training rows (mass_class) that the residuals belong to.
        resid: Inner-fold out-of-fold residuals of the training rows.

    Returns:
        Dataframe indexed like test with crps, expected_cost (smearing), cover50 / cover80 / cover95 and mu.
    """
    out = pd.DataFrame(index=test.index)
    errors = test["log_cost"].values - mu
    for c in test["mass_class"].unique():
        sel = (test["mass_class"] == c).values
        r = resid[(train["mass_class"] == c).values]
        idx = test.index[sel]
        out.loc[idx, "crps"] = crps_empirical(errors[sel], r)
        out.loc[idx, "expected_cost"] = np.exp(mu[sel]) * np.mean(np.exp(r))
        for level in LEVELS:
            low, high = np.quantile(r, [0.5 - level / 2, 0.5 + level / 2])
            out.loc[idx, f"cover{int(level * 100)}"] = ((errors[sel] >= low) & (errors[sel] <= high)).astype(float)
    out["mu"] = mu
    return out


def cross_validate(df, folds, formula=FORMULA):
    """Out-of-fold scores of the model: outer folds given, residual sets from inner folds within each training fold."""
    rows = []
    for k in np.unique(folds):
        train, test = df[folds != k], df[folds == k]
        resid = inner_residuals(train, formula)
        rows.append(score_predictive(test, predict_mixed(fit_mixed(train, formula), test), train, resid))
    return pd.concat(rows).loc[df.index]


def bootstrap_counts(groups, n_boot=10_000, seed=SEED):
    """Group resampling counts (n_boot x n_groups) and each report's group code, for group-bootstrap CIs."""
    codes, uniques = pd.factorize(groups)
    rng = np.random.default_rng(seed)
    counts = np.stack([np.bincount(rng.integers(0, len(uniques), len(uniques)), minlength=len(uniques))
                       for _ in range(n_boot)])
    return counts, codes


def bootstrap_ratio(counts, codes, num, den):
    """Ratio sum(num) / sum(den) for each bootstrap draw (e.g. a mean difference with den = 1)."""
    n_groups = counts.shape[1]
    return (counts @ np.bincount(codes, weights=num, minlength=n_groups)) / (
        counts @ np.bincount(codes, weights=den, minlength=n_groups))


def cost_capture(predicted, cost, weights=None):
    """Normalised Gini of observed cost ordered by predicted cost, and the cost share in the top 10% / 20% of reports.

    Args:
        predicted: Predicted expected cost per report.
        cost: Observed cost per report.
        weights: Optional report weights (e.g. bootstrap counts).

    Returns:
        (normalised Gini, top-10% share, top-20% share)
    """
    w = np.ones(len(cost)) if weights is None else weights

    def lorenz(order):
        return np.cumsum(w[order]) / w.sum(), np.cumsum(w[order] * cost[order]) / np.sum(w * cost)

    share_reports, share_cost = lorenz(np.argsort(-predicted))
    oracle_reports, oracle_cost = lorenz(np.argsort(-cost))
    gini = 2 * np.trapezoid(share_cost, share_reports) - 1
    gini_oracle = 2 * np.trapezoid(oracle_cost, oracle_reports) - 1
    return gini / gini_oracle, np.interp(0.1, share_reports, share_cost), np.interp(0.2, share_reports, share_cost)
