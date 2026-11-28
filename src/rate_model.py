"""Q1 strike-rate model: random-walk empirical Bayes for each airport's strike rate per operation.

For training years t = 2016..T and airports i:
    E_it = r_t * n_it, with r_t = all strikes / all operations in year t (the national rate)
    theta_i,2016 ~ Gamma(k, k)                              relative rate (1 = national rate)
    log theta_it = log theta_i,t-1 + eta_it, eta ~ N(0, sigma^2)   the airport's rate moves year to year
    y_it | theta_it ~ NB(theta_it * E_it, psi)              year noise, variance mu + mu^2 / psi
(k, psi, sigma) are fitted by maximum marginal likelihood with a forward filter on a grid of theta.
With sigma fixed near 0 (SIGMA_EB) the model is the constant-rate empirical Bayes model (EB).
"""
import numpy as np
import pandas as pd
from scipy import optimize
from scipy.special import gammaln, logsumexp

from src.scoring import score_pmf

# Grid of theta values (log-spaced) on which the filter works
LOG_GRID = np.linspace(np.log(1e-6), np.log(1e2), 800)
GRID = np.exp(LOG_GRID)
SIGMA_EB = 0.001
PARAM_BOUNDS = {"k": (0.05, 20.0), "psi": (0.5, 500.0), "sigma": (0.001, 2.0)}


def nb_logpmf(y, mu, psi):
    """Negative binomial log pmf with mean mu and size psi (variance mu + mu^2 / psi)."""
    return (gammaln(y + psi) - gammaln(psi) - gammaln(y + 1)
            + psi * np.log(psi / (psi + mu)) + y * np.log(mu / (psi + mu)))


def fold_inputs(y_wide, n_wide, years):
    """Counts, expected counts at the national rate, and the national rates for the given years.

    Args:
        y_wide: Strikes, airports x years.
        n_wide: Operations, airports x years.
        years: Training years in order.

    Returns:
        y (array), expected (array) and the national rate per year (Series).
    """
    rate = y_wide[years].sum() / n_wide[years].sum()
    return y_wide[years].to_numpy(float), (n_wide[years] * rate).to_numpy(), rate


def initial_mass(k):
    """Gamma(k, k) prior as probability masses on the theta grid."""
    log_density = k * np.log(k) - gammaln(k) + k * LOG_GRID - k * GRID  # density of log theta
    return np.exp(log_density - logsumexp(log_density))


def transition(sigma):
    """Random-walk step in log theta: row g holds next year's masses given theta = GRID[g]."""
    log_kernel = -0.5 * ((LOG_GRID[None, :] - LOG_GRID[:, None]) / sigma) ** 2
    return np.exp(log_kernel - logsumexp(log_kernel, axis=1, keepdims=True))


def forward_filter(k, psi, sigma, y, expected):
    """Run the filter over the years for all airports.

    Returns:
        Log marginal likelihood per airport, filtered masses of theta in the last year, transition matrix.
    """
    trans = transition(sigma)
    mass = np.tile(initial_mass(k), (y.shape[0], 1))
    loglik = np.zeros(y.shape[0])
    for t in range(y.shape[1]):
        if t > 0:
            mass = mass @ trans
        log_joint = np.log(mass + 1e-300) + nb_logpmf(y[:, t:t + 1], expected[:, t:t + 1] * GRID[None, :], psi)
        norm = logsumexp(log_joint, axis=1)
        loglik += norm
        mass = np.exp(log_joint - norm[:, None])
    return loglik, mass, trans


def fit(y, expected, sigma=None):
    """Fit (k, psi, sigma) by maximum marginal likelihood; sigma=SIGMA_EB gives EB.

    Args:
        y: Counts, airports x years.
        expected: Expected counts at the national rate, same shape.
        sigma: Fixed sigma, or None to estimate it.

    Returns:
        Dict with k, psi, sigma, loglik, converged, and the filtered masses and transition for forecasting.
    """
    names = ["k", "psi"] + (["sigma"] if sigma is None else [])
    x0 = {"k": np.log(0.8), "psi": np.log(15.0), "sigma": np.log(0.1)}
    bounds = [tuple(np.log(PARAM_BOUNDS[name])) for name in names]

    def params(x):
        values = dict(zip(names, np.exp(x)))
        values.setdefault("sigma", sigma)
        return values

    result = optimize.minimize(lambda x: -forward_filter(**params(x), y=y, expected=expected)[0].sum(),
                               x0=[x0[name] for name in names], method="L-BFGS-B", bounds=bounds)
    values = params(result.x)
    loglik, mass, trans = forward_filter(**values, y=y, expected=expected)
    return {**values, "loglik": loglik.sum(), "converged": result.success, "mass": mass, "transition": trans}


def predictive_pmf(weights, mu0, psi, y=0):
    """Predictive pmf of next year's count: NB(theta * mu0, psi) mixed over the theta masses.

    Args:
        weights: Masses of theta on the grid (one airport).
        mu0: Expected count at the national rate for the forecast year.
        psi: NB size.
        y: Observed count, if any (the pmf is extended to cover it).

    Returns:
        Array of probabilities for counts 0..M.
    """
    keep = weights > weights.max() * 1e-10
    w, theta = weights[keep] / weights[keep].sum(), GRID[keep]
    mean = np.sum(w * theta) * mu0
    second = np.sum(w * (theta * mu0 + (theta * mu0) ** 2 * (1 + 1 / psi)))
    sd = np.sqrt(max(second - mean ** 2, 1e-12))
    m = np.arange(int(max(y, mean + 12 * sd + 20)) + 1)
    pmf = np.exp(nb_logpmf(m[:, None], theta[None, :] * mu0, psi)) @ w
    return pmf / pmf.sum()


def forecast_scores(y_wide, n_wide, origin, sigma=None):
    """Fit on 2016..origin and score the forecasts of origin + 1 for every airport.

    Args:
        y_wide: Strikes, airports x years.
        n_wide: Operations, airports x years.
        origin: Last training year T.
        sigma: Fixed sigma (SIGMA_EB for EB) or None to estimate it.

    Returns:
        The fit dict and a dataframe with one scored forecast per airport.
    """
    years = list(range(2016, origin + 1))
    y, expected, rate = fold_inputs(y_wide, n_wide, years)
    result = fit(y, expected, sigma)
    ahead = result["mass"] @ result["transition"]
    rows = []
    for i, locid in enumerate(y_wide.index):
        y_next = int(y_wide.loc[locid, origin + 1])
        pmf = predictive_pmf(ahead[i], rate[origin] * n_wide.loc[locid, origin + 1], result["psi"], y_next)
        rows.append({"locid": locid, "origin": origin, "test_year": origin + 1, "y": y_next,
                     **score_pmf(pmf, y_next)})
    return result, pd.DataFrame(rows)


def airport_rates(y_wide, n_wide, years, level=0.95):
    """Fit on the given years and estimate each airport's current strike rate per 10,000 operations.

    Args:
        y_wide: Strikes, airports x years.
        n_wide: Operations, airports x years.
        years: Years to fit; the rate is for the last one.
        level: Credible interval level.

    Returns:
        The fit dict and a dataframe with the relative rate and the rate per 10k operations with its interval.
    """
    y, expected, rate = fold_inputs(y_wide, n_wide, years)
    result = fit(y, expected)
    cdf = np.cumsum(result["mass"], axis=1)
    tail = (1 - level) / 2
    quantile = lambda q: GRID[np.argmax(cdf >= q, axis=1)]
    scale = rate[years[-1]] * 1e4
    rates = pd.DataFrame({
        "relative_rate": result["mass"] @ GRID,
        "rate_per_10k": result["mass"] @ GRID * scale,
        "rate_low": quantile(tail) * scale,
        "rate_high": quantile(1 - tail) * scale,
        "observed_rate_per_10k": y_wide[years[-1]] / n_wide[years[-1]] * 1e4,
    }, index=y_wide.index)
    return result, rates
