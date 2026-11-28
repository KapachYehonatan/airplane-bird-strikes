"""Logistic GLMM with independent random intercepts, fitted by the Laplace approximation (lme4-style PIRLS)."""
import numpy as np
import pandas as pd
import patsy
import scipy.sparse as sp
from scipy import optimize
from scipy.linalg import cho_factor, cho_solve


def _design(train, formula, random):
    y, X = patsy.dmatrices(formula, train, return_type="dataframe")
    blocks, levels = [], {}
    for column in random.values():
        codes, uniques = pd.factorize(train[column])
        blocks.append(sp.csr_matrix((np.ones(len(codes)), (np.arange(len(codes)), codes)), shape=(len(codes), len(uniques))))
        levels[column] = pd.Index(uniques)
    return y.to_numpy().ravel(), X, sp.hstack(blocks).tocsr(), levels


def _mode(y, X, Z, scale, start):
    """Joint mode of beta and v (b = scale * v) for fixed scales: penalized Newton with step halving."""
    p = X.shape[1]
    A = sp.hstack([sp.csr_matrix(X), Z @ sp.diags(scale)]).tocsr()
    penalty = np.r_[np.zeros(p), np.ones(Z.shape[1])]
    theta = start.copy()

    def objective(t):
        eta = A @ t
        return np.sum(y * eta - np.logaddexp(0, eta)) - 0.5 * np.sum(penalty * t ** 2)

    value = objective(theta)
    for _ in range(50):
        eta = A @ theta
        mu = 1 / (1 + np.exp(-eta))
        w = mu * (1 - mu)
        grad = A.T @ (y - mu) - penalty * theta
        H = (A.T @ sp.diags(w) @ A).toarray() + np.diag(penalty) + 1e-8 * np.eye(len(theta))
        step = cho_solve(cho_factor(H), grad)
        for _ in range(30):
            new = objective(theta + step)
            if new >= value - 1e-10:
                break
            step /= 2
        theta, old = theta + step, value
        value = new
        if abs(value - old) < 1e-8 * (1 + abs(value)):
            break
    eta = A @ theta
    mu = 1 / (1 + np.exp(-eta))
    Zs = Z @ sp.diags(scale)
    Hvv = (Zs.T @ sp.diags(mu * (1 - mu)) @ Zs).toarray() + np.eye(Z.shape[1])
    logdet = 2 * np.sum(np.log(np.diag(np.linalg.cholesky(Hvv))))
    return theta, value, logdet


def fit_laplace(train, formula, random):
    """Fit the GLMM; the random-effect SDs maximise the Laplace-approximated marginal likelihood.

    Returns:
        Dict with fixed effects (Series), random effects per grouping column (Series of b), and taus.
    """
    y, X, Z, levels = _design(train, formula, random)
    sizes = [len(levels[c]) for c in random.values()]
    p = X.shape[1]
    # Start: plain logistic fit for the fixed effects
    import statsmodels.api as sm
    beta0 = sm.GLM(y, X.to_numpy(), family=sm.families.Binomial()).fit().params
    state = {"theta": np.r_[beta0, np.zeros(Z.shape[1])]}

    def neg_laplace(log_tau):
        scale = np.repeat(np.exp(log_tau), sizes)
        theta, value, logdet = _mode(y, X.to_numpy(), Z, scale, state["theta"])
        state["theta"] = theta
        return -(value - 0.5 * logdet)

    opt = optimize.minimize(neg_laplace, x0=np.log([1.0, 0.5]), method="Nelder-Mead",
                            options={"xatol": 1e-3, "fatol": 1e-3})
    tau = np.exp(opt.x)
    scale = np.repeat(tau, sizes)
    theta, _, _ = _mode(y, X.to_numpy(), Z, scale, state["theta"])
    beta = pd.Series(theta[:p], index=X.columns)
    b = theta[p:] * scale
    effects, start = {}, 0
    for column, size in zip(random.values(), sizes):
        effects[column] = pd.Series(b[start:start + size], index=levels[column])
        start += size
    return {"beta": beta, "effects": effects, "taus": dict(zip(random.keys(), tau)), "design_info": X.design_info,
            "converged": opt.success, "evaluations": opt.nfev}


def predict_laplace(fitted, data):
    X = patsy.build_design_matrices([fitted["design_info"]], data, return_type="dataframe")[0]
    eta = X.to_numpy() @ fitted["beta"].to_numpy()
    for column, effects in fitted["effects"].items():
        eta = eta + data[column].map(effects).fillna(0.0).to_numpy()
    return 1 / (1 + np.exp(-eta))
