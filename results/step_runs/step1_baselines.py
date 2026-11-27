"""Q1 Step 1: no-skill, naive and NB empirical-Bayes forecasts on rolling-origin CV (2016-2023)."""
import sys
import time

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.special import gammaln, logsumexp

ROOT = "C:/Projects/bird-strike-risk"
OUT = "C:/Users/Yonatan/AppData/Local/Temp/claude/9919beaa12ed540b/cfe40b98-1fce-44d0-96d4-670cc1e7c8b4/scratchpad"
sys.path.insert(0, ROOT)
from src.airport_year import build_airport_year, load_airport_attributes
from src.filters import drop_holdout

ORIGINS = range(2018, 2023)
SEED = 42
N_BOOT = 10_000
# Integration grid for theta: log-spaced, trapezoid weights in log(theta)
LOG_GRID = np.linspace(np.log(1e-8), np.log(1e2), 3000)
GRID = np.exp(LOG_GRID)
LOG_STEP = np.log(np.gradient(LOG_GRID)) + LOG_GRID  # log(d theta) for each grid point


def nb_logpmf(y, mu, psi):
    """Negative binomial log pmf with mean mu and size psi (variance mu + mu^2 / psi)."""
    return (gammaln(y + psi) - gammaln(psi) - gammaln(y + 1)
            + psi * np.log(psi / (psi + mu)) + y * np.log(mu / (psi + mu)))


def gamma_logpdf(theta, k):
    """Gamma(k, rate k) log density (mean 1, variance 1/k)."""
    return k * np.log(k) - gammaln(k) + (k - 1) * np.log(theta) - k * theta


def airport_loglik(y, expected, psi):
    """Sum over years of log NB(y_it; theta * E_it, psi) for every airport and grid point -> (airports, grid)."""
    mu = expected[:, :, None] * GRID[None, None, :]
    return nb_logpmf(y[:, :, None], mu, psi).sum(axis=1)


def neg_marginal_loglik(log_params, y, expected):
    k, psi = np.exp(log_params)
    log_joint = airport_loglik(y, expected, psi) + gamma_logpdf(GRID, k)[None, :] + LOG_STEP[None, :]
    return -logsumexp(log_joint, axis=1).sum()


def fit_eb(y, expected):
    """Fit (k, psi) by maximum marginal likelihood; return k, psi and posterior weights over the grid."""
    result = optimize.minimize(neg_marginal_loglik, x0=np.log([1.0, 10.0]), args=(y, expected), method="L-BFGS-B")
    k, psi = np.exp(result.x)
    log_post = airport_loglik(y, expected, psi) + gamma_logpdf(GRID, k)[None, :] + LOG_STEP[None, :]
    post = np.exp(log_post - logsumexp(log_post, axis=1, keepdims=True))
    return k, psi, post, result


def score_pmf(pmf, y):
    """CRPS, 95% interval and mean from a pmf over 0..M (M >= y)."""
    cdf = np.cumsum(pmf)
    m = np.arange(len(pmf))
    crps = np.sum((cdf - (m >= y)) ** 2)
    low = int(np.searchsorted(cdf, 0.025))
    high = int(np.searchsorted(cdf, 0.975))
    return crps, low, high


def poisson_scores(mu, y):
    if mu == 0:
        return float(y), 0, 0
    upper = int(max(y, mu + 12 * np.sqrt(mu) + 20))
    pmf = stats.poisson.pmf(np.arange(upper + 1), mu)
    return score_pmf(pmf, y)


def eb_scores(post_weights, mu0, psi, y):
    """Posterior predictive pmf: mixture over the theta grid of NB(theta * mu0, psi)."""
    keep = post_weights > post_weights.max() * 1e-10
    w, theta = post_weights[keep] / post_weights[keep].sum(), GRID[keep]
    mean = np.sum(w * theta) * mu0
    second = np.sum(w * (theta * mu0 + (theta * mu0) ** 2 * (1 + 1 / psi)))
    sd = np.sqrt(max(second - mean ** 2, 1e-12))
    upper = int(max(y, mean + 12 * sd + 20))
    m = np.arange(upper + 1)
    pmf = np.exp(nb_logpmf(m[:, None], theta[None, :] * mu0, psi)) @ w
    crps, low, high = score_pmf(pmf / pmf.sum(), y)
    return crps, low, high, mean


def poisson_deviance(y, mu):
    if mu == 0:
        return 0.0 if y == 0 else np.inf
    return 2 * ((y * np.log(y / mu) if y > 0 else 0.0) - (y - mu))


def main():
    log = []
    strikes = drop_holdout(pd.read_parquet(f"{ROOT}/data/processed/strikes_clean.parquet",
                                           columns=["raw_row_id", "incident_year", "airport_id"]), log)
    traffic = drop_holdout(pd.read_parquet(f"{ROOT}/data/processed/atads_airport_year.parquet"), log, year_col="year")
    ay = build_airport_year(strikes, traffic, load_airport_attributes(), range(2016, 2024), log)
    y_wide = ay.pivot(index="locid", columns="year", values="strikes")
    n_wide = ay.pivot(index="locid", columns="year", values="total_operations").astype(float)
    airports = y_wide.index

    rows, fits = [], []
    for origin in ORIGINS:
        train_years = list(range(2016, origin + 1))
        rate = y_wide[train_years].sum() / n_wide[train_years].sum()  # national rate per training year
        y_train = y_wide[train_years].to_numpy(float)
        expected = (n_wide[train_years] * rate).to_numpy()
        start = time.time()
        k, psi, post, result = fit_eb(y_train, expected)
        smr = y_train.sum(1) / expected.sum(1)
        theta_mean = post @ GRID
        fits.append({"origin": origin, "k": k, "psi": psi, "converged": result.success, "seconds": time.time() - start,
                     "sd_theta": 1 / np.sqrt(k), "smr": smr, "theta_mean": theta_mean})
        print(f"T={origin}: k={k:.3f} psi={psi:.3f} converged={result.success} ({time.time() - start:.0f}s)", flush=True)

        test_year = origin + 1
        size_quartile = pd.qcut(n_wide[origin], 4, labels=[1, 2, 3, 4])
        for i, locid in enumerate(airports):
            y = int(y_wide.loc[locid, test_year])
            n_next = n_wide.loc[locid, test_year]
            mu_noskill = rate[origin] * n_next
            mu_naive = y_wide.loc[locid, origin] / n_wide.loc[locid, origin] * n_next
            crps_eb, lo_eb, hi_eb, mu_eb = eb_scores(post[i], rate[origin] * n_next, psi, y)
            for model, mu, (crps, lo, hi) in [("no_skill", mu_noskill, poisson_scores(mu_noskill, y)),
                                              ("naive", mu_naive, poisson_scores(mu_naive, y)),
                                              ("eb", mu_eb, (crps_eb, lo_eb, hi_eb))]:
                rows.append({"origin": origin, "test_year": test_year, "locid": locid, "model": model, "y": y,
                             "operations": n_next, "size_quartile": int(size_quartile[locid]), "forecast": mu,
                             "crps": crps, "low": lo, "high": hi, "covered": lo <= y <= hi,
                             "deviance": poisson_deviance(y, mu)})
    scores = pd.DataFrame(rows)
    scores.to_parquet(f"{OUT}/step1_scores.parquet")
    pd.to_pickle(fits, f"{OUT}/step1_fits.pkl")
    print("saved", len(scores))


if __name__ == "__main__":
    main()
