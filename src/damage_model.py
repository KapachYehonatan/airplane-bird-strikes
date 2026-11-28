"""Q2 damage model: probability of any damage given a reported airplane strike.

Final model (Q2 Steps 1-4): logistic GLMM with fixed effects for animal size, flight phase, airborne height band,
aircraft mass class, number struck, time of day, year and month, plus random intercepts for species and operator,
fitted by the Laplace approximation (lme4-style penalized IRLS; see fit_glmm). The Step 1 logistic model (no month,
no random effects) is kept as the comparator.
"""
import numpy as np
import pandas as pd
import patsy
import scipy.sparse as sp
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import optimize
from scipy.linalg import cho_factor, cho_solve
from sklearn.model_selection import GroupKFold

HEIGHT_BINS = [-1, 100, 500, 1000, 3000, 10000, np.inf]
HEIGHT_LABELS = ["0-100", "101-500", "501-1000", "1001-3000", "3001-10000", ">10000"]
LOGISTIC_FORMULA = ("damage ~ C(size_level, Treatment('Small')) + C(phase_group, Treatment('ground'))"
                    " + C(height_band, Treatment('0-100')) + C(mass_level, Treatment('4'))"
                    " + C(struck_level, Treatment('1')) + C(tod_level, Treatment('Day'))"
                    " + C(year_level, Treatment('2016'))")
FORMULA = LOGISTIC_FORMULA + " + C(month_level, Treatment('1'))"
RANDOM = {"species": "species", "operator": "operator_group"}


def add_model_columns(df):
    """Add the categorical model terms to the Q2 table (levels fixed in the Q2 Step 1 plan).

    Height is nested in airborne phases: its reference band (0-100 ft) is also the code for ground and
    unknown-phase reports, so height dummies are contrasts among airborne strikes and do not repeat phase.

    Args:
        df: Q2 table from src/damage_data.py::build_damage_table.

    Returns:
        Copy of df with size_level, height_band, mass_level, struck_level, tod_level, year_level, month_level,
        operator_group and group (airport, or the report itself when the airport is unknown).
    """
    df = df.copy()
    df["size_level"] = df["size"].astype(str).replace("nan", "Unknown")
    band = pd.cut(df["height"], HEIGHT_BINS, labels=HEIGHT_LABELS).astype(str)
    df["height_band"] = np.where(~df["airborne"], "0-100", np.where(df["height"].isna(), "airborne unknown", band))
    df["mass_level"] = df["ac_mass"].astype("string").fillna("Unknown").astype(str)
    df["struck_level"] = df["num_struck"].astype(str).replace({"nan": "Unknown", "11-100": "11+", "More than 100": "11+"})
    df["tod_level"] = df["time_of_day"].fillna("Unknown")
    df["year_level"] = df["incident_year"].astype(str)
    df["month_level"] = df["incident_month"].astype(str)
    df["operator_group"] = df["operator"].fillna("MISSING")
    df["group"] = df["airport_id"].fillna("no airport " + df["index_nr"].astype(str))
    return df


def assign_folds(df, n_splits=5, seed=42):
    """Fold number per report, grouped by airport (reports without an airport are their own groups)."""
    folds = np.empty(len(df), dtype=int)
    splitter = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for k, (_, test_idx) in enumerate(splitter.split(df, df["damage"], df["group"])):
        folds[test_idx] = k
    return folds


def fit_logistic(train, formula=LOGISTIC_FORMULA):
    """Unpenalised logistic regression (the Q2 Step 1 model)."""
    return smf.glm(formula, data=train, family=sm.families.Binomial()).fit()


def _joint_mode(y, X, Z, scale, start, weights):
    """Joint mode of the fixed effects beta and the scaled random effects v (b = scale * v) for fixed scales.

    Maximises the penalized log-likelihood  sum(w * (y*eta - log(1 + exp(eta)))) - v'v / 2  by Newton steps with step
    halving. Returns the mode, the penalized log-likelihood, log det of the random-effect block of the Hessian
    (for the Laplace approximation) and the full negative Hessian (for standard errors).
    """
    p = X.shape[1]
    A = sp.hstack([sp.csr_matrix(X), Z @ sp.diags(scale)]).tocsr()
    penalty = np.r_[np.zeros(p), np.ones(Z.shape[1])]
    theta = start.copy()

    def objective(t):
        eta = A @ t
        return np.sum(weights * (y * eta - np.logaddexp(0, eta))) - 0.5 * np.sum(penalty * t ** 2)

    value = objective(theta)
    for _ in range(50):
        mu = 1 / (1 + np.exp(-(A @ theta)))
        grad = A.T @ (weights * (y - mu)) - penalty * theta
        hessian = (A.T @ sp.diags(weights * mu * (1 - mu)) @ A).toarray() + np.diag(penalty) + 1e-8 * np.eye(len(theta))
        step = cho_solve(cho_factor(hessian), grad)
        for _ in range(30):
            new_value = objective(theta + step)
            if new_value >= value - 1e-10:
                break
            step /= 2
        theta, old_value, value = theta + step, value, new_value
        if abs(value - old_value) < 1e-8 * (1 + abs(value)):
            break
    mu = 1 / (1 + np.exp(-(A @ theta)))
    hessian = (A.T @ sp.diags(weights * mu * (1 - mu)) @ A).toarray() + np.diag(penalty)
    log_det = 2 * np.sum(np.log(np.diag(np.linalg.cholesky(hessian[p:, p:]))))
    return theta, value, log_det, hessian


def fit_glmm(train, formula=FORMULA, random=RANDOM, weights=None):
    """Fit the logistic GLMM with independent random intercepts by the Laplace approximation.

    For given random-effect SDs (tau) the fixed and random effects are the joint mode of the penalized likelihood
    (as lme4's PIRLS). The taus maximise the Laplace-approximated marginal log-likelihood
    (penalized log-likelihood at the mode - log det(random-effect Hessian block) / 2), found by Nelder-Mead on log tau.

    Args:
        train: Reports with the model columns.
        formula: Fixed-effect formula.
        random: {component name: grouping column} for the random intercepts.
        weights: Optional case weights (e.g. bootstrap counts); default 1 per report.

    Returns:
        Dict with the fixed effects (beta) and their covariance (conditional on tau), the random effects per grouping
        column (mean and SD per level), the taus, the design info and whether the tau search converged.
    """
    y, X = patsy.dmatrices(formula, train, return_type="dataframe")
    y = y.to_numpy().ravel()
    weights = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)
    blocks, levels = [], {}
    for column in random.values():
        codes, uniques = pd.factorize(train[column])
        blocks.append(sp.csr_matrix((np.ones(len(codes)), (np.arange(len(codes)), codes)),
                                    shape=(len(codes), len(uniques))))
        levels[column] = pd.Index(uniques)
    Z = sp.hstack(blocks).tocsr()
    sizes = [len(levels[column]) for column in random.values()]
    p = X.shape[1]

    # Start from the plain logistic fit; each tau evaluation warm-starts from the previous mode
    beta_start = sm.GLM(y, X.to_numpy(), family=sm.families.Binomial(), freq_weights=weights).fit().params
    state = {"theta": np.r_[beta_start, np.zeros(Z.shape[1])]}

    def negative_laplace(log_tau):
        theta, value, log_det, _ = _joint_mode(y, X.to_numpy(), Z, np.repeat(np.exp(log_tau), sizes), state["theta"],
                                               weights)
        state["theta"] = theta
        return -(value - 0.5 * log_det)

    search = optimize.minimize(negative_laplace, x0=np.log(np.ones(len(sizes)) * 0.75), method="Nelder-Mead",
                               options={"xatol": 1e-3, "fatol": 1e-3})
    tau = np.exp(search.x)
    scale = np.repeat(tau, sizes)
    theta, _, _, hessian = _joint_mode(y, X.to_numpy(), Z, scale, state["theta"], weights)
    covariance = np.linalg.inv(hessian)
    beta = pd.Series(theta[:p], index=X.columns)
    effects, start = {}, p
    for column, size in zip(random.values(), sizes):
        block = slice(start, start + size)
        s = scale[block.start - p:block.stop - p]
        effects[column] = pd.DataFrame({"mean": theta[block] * s, "sd": np.sqrt(np.diag(covariance)[block]) * s},
                                       index=levels[column])
        start += size
    return {"beta": beta, "beta_cov": pd.DataFrame(covariance[:p, :p], index=X.columns, columns=X.columns),
            "effects": effects, "taus": dict(zip(random.keys(), tau)), "design_info": X.design_info,
            "converged": bool(search.success)}


def predict_glmm(fitted, data):
    """Predicted probability of damage: fixed effects plus random effects (0 for levels unseen in fitting)."""
    X = patsy.build_design_matrices([fitted["design_info"]], data, return_type="dataframe")[0]
    linear = X.to_numpy() @ fitted["beta"].to_numpy()
    for column, effects in fitted["effects"].items():
        linear = linear + data[column].map(effects["mean"]).fillna(0.0).to_numpy()
    return 1 / (1 + np.exp(-linear))


def fixed_effect_table(fitted):
    """Odds ratios of the fixed effects with approximate 95% Wald intervals (conditional on the fitted taus)."""
    se = np.sqrt(np.diag(fitted["beta_cov"]))
    beta = fitted["beta"]
    return pd.DataFrame({"OR": np.exp(beta), "low": np.exp(beta - 1.96 * se), "high": np.exp(beta + 1.96 * se)})


def log_loss_rows(y, p):
    """Log loss per report."""
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def calibration_slope(y, p):
    """Slope of a logistic regression of the outcome on the logit of the prediction (1 = ideal)."""
    x = np.log(p / (1 - p))
    return sm.GLM(y, sm.add_constant(x), family=sm.families.Binomial()).fit().params[1]
