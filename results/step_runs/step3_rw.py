"""Q1 Step 3: airport-level random walk in log theta (state-space EB), forward filter on a theta grid."""
import sys
import time

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.special import gammaln, logsumexp

OUT = "C:/Users/Yonatan/AppData/Local/Temp/claude/9919beaa12ed540b/cfe40b98-1fce-44d0-96d4-670cc1e7c8b4/scratchpad"
ROOT = "C:/Projects/bird-strike-risk"
sys.path.insert(0, OUT)
sys.path.insert(0, ROOT)
from step1_baselines import nb_logpmf
from diag_eb import load_table

ORIGINS = range(2018, 2023)
LOG_GRID = np.linspace(np.log(1e-6), np.log(1e2), 800)
GRID = np.exp(LOG_GRID)
SIGMA_BOUNDS = (np.log(0.001), np.log(2.0))
rng = np.random.default_rng(42)


def initial_mass(k):
    """Gamma(k, k) prior as probability masses on the log-theta grid."""
    log_density = k * np.log(k) - gammaln(k) + k * LOG_GRID - k * GRID  # density in log theta: p(theta) * theta
    return np.exp(log_density - logsumexp(log_density))


def kernel(sigma):
    """Random-walk transition in log theta: row g gives the masses of next year's theta given theta_g."""
    diff = LOG_GRID[None, :] - LOG_GRID[:, None]
    log_k = -0.5 * (diff / sigma) ** 2
    return np.exp(log_k - logsumexp(log_k, axis=1, keepdims=True))


def forward_filter(params, y, expected):
    """Forward filter for all airports. Returns the log marginal likelihood per airport and filtered masses at T."""
    k, psi, sigma = np.exp(params)
    trans = kernel(sigma)
    mass = np.tile(initial_mass(k), (y.shape[0], 1))
    loglik = np.zeros(y.shape[0])
    for t in range(y.shape[1]):
        if t > 0:
            mass = mass @ trans
        log_obs = nb_logpmf(y[:, t:t + 1], expected[:, t:t + 1] * GRID[None, :], psi)
        log_joint = np.log(mass + 1e-300) + log_obs
        norm = logsumexp(log_joint, axis=1)
        loglik += norm
        mass = np.exp(log_joint - norm[:, None])
    return loglik, mass, trans


def fit_rw(y, expected, fixed_sigma=None, x0=(np.log(0.8), np.log(15.0), np.log(0.1))):
    """(k, psi, sigma) by maximum marginal likelihood; sigma can be fixed (used for the EB check and the profile)."""
    if fixed_sigma is None:
        objective = lambda p: -forward_filter(p, y, expected)[0].sum()
        bounds = [(np.log(0.05), np.log(20)), (np.log(0.5), np.log(500)), SIGMA_BOUNDS]
        result = optimize.minimize(objective, x0=np.asarray(x0), method="L-BFGS-B", bounds=bounds)
        params = result.x
    else:
        objective = lambda p: -forward_filter(np.append(p, np.log(fixed_sigma)), y, expected)[0].sum()
        result = optimize.minimize(objective, x0=np.asarray(x0[:2]), method="L-BFGS-B",
                                   bounds=[(np.log(0.05), np.log(20)), (np.log(0.5), np.log(500))])
        params = np.append(result.x, np.log(fixed_sigma))
    loglik, mass, trans = forward_filter(params, y, expected)
    return np.exp(params), loglik.sum(), mass, trans, result


def predictive(weights, mu0, psi, y):
    """Predictive pmf summary (mean, variance, PIT, CRPS, central-interval coverage) for one airport-year."""
    keep = weights > weights.max() * 1e-10
    w, theta = weights[keep] / weights[keep].sum(), GRID[keep]
    mean = np.sum(w * theta) * mu0
    second = np.sum(w * (theta * mu0 + (theta * mu0) ** 2 * (1 + 1 / psi)))
    var = max(second - mean ** 2, 1e-12)
    upper = int(max(y, mean + 12 * np.sqrt(var) + 20))
    m = np.arange(upper + 1)
    pmf = np.exp(nb_logpmf(m[:, None], theta[None, :] * mu0, psi)) @ w
    pmf /= pmf.sum()
    cdf = np.cumsum(pmf)
    out = {"mean": mean, "var": var, "pit": (cdf[y - 1] if y > 0 else 0.0) + rng.uniform() * pmf[y],
           "crps": np.sum((cdf - (m >= y)) ** 2)}
    for level in (0.5, 0.8, 0.95):
        low, high = np.searchsorted(cdf, (1 - level) / 2), np.searchsorted(cdf, 1 - (1 - level) / 2)
        out[f"cov{int(level * 100)}"] = low <= y <= high
    return out


def score_fold(y_wide, n_wide, origin, params, mass, trans):
    k, psi, sigma = params
    years = list(range(2016, origin + 1))
    rate = y_wide[years].sum() / n_wide[years].sum()
    theta_filtered = mass @ GRID
    ahead = mass @ trans
    rows = []
    for i, locid in enumerate(y_wide.index):
        y_next = int(y_wide.loc[locid, origin + 1])
        pred = predictive(ahead[i], rate[origin] * n_wide.loc[locid, origin + 1], psi, y_next)
        rows.append({"origin": origin, "test_year": origin + 1, "locid": locid, "y": y_next,
                     "theta": theta_filtered[i], "expected_last": rate[origin] * n_wide.loc[locid, origin],
                     "y_last": y_wide.loc[locid, origin], **pred})
    return pd.DataFrame(rows)


def fold_inputs(y_wide, n_wide, origin):
    years = list(range(2016, origin + 1))
    rate = y_wide[years].sum() / n_wide[years].sum()
    return y_wide[years].to_numpy(float), (n_wide[years] * rate).to_numpy()


def main():
    ay = load_table()
    y_wide = ay.pivot(index="locid", columns="year", values="strikes")
    n_wide = ay.pivot(index="locid", columns="year", values="total_operations").astype(float)
    eb_fits = {f["origin"]: f for f in pd.read_pickle(f"{OUT}/step1_fits.pkl")}

    # Implementation check: sigma at its lower bound must reproduce EB (k, psi) and CV CRPS within 0.5%
    check = []
    for origin in ORIGINS:
        y, expected = fold_inputs(y_wide, n_wide, origin)
        params, _, mass, trans, _ = fit_rw(y, expected, fixed_sigma=0.001)
        frame = score_fold(y_wide, n_wide, origin, params, mass, trans)
        check.append(frame)
        print(f"check T={origin}: k={params[0]:.3f} (EB {eb_fits[origin]['k']:.3f}) "
              f"psi={params[1]:.3f} (EB {eb_fits[origin]['psi']:.3f})", flush=True)
    check_crps = pd.concat(check).crps.mean()
    print(f"check CRPS {check_crps:.3f} vs EB 4.897 ({100 * (check_crps / 4.897 - 1):+.2f}%)", flush=True)
    if abs(check_crps / 4.897 - 1) > 0.005:
        print("IMPLEMENTATION CHECK FAILED: stopping before scoring")
        return

    # Candidate: free sigma
    rows, fits = [], []
    for origin in ORIGINS:
        start = time.time()
        y, expected = fold_inputs(y_wide, n_wide, origin)
        params, loglik, mass, trans, result = fit_rw(y, expected)
        fits.append({"origin": origin, "k": params[0], "psi": params[1], "sigma": params[2], "loglik": loglik,
                     "converged": result.success})
        print(f"T={origin}: k={params[0]:.3f} psi={params[1]:.3f} sigma={params[2]:.4f} "
              f"converged={result.success} ({time.time() - start:.0f}s)", flush=True)
        rows.append(score_fold(y_wide, n_wide, origin, params, mass, trans))
    pd.concat(rows, ignore_index=True).to_parquet(f"{OUT}/step3_oof.parquet")
    pd.DataFrame(fits).to_csv(f"{OUT}/step3_fits.csv", index=False)

    # Profile-likelihood 95% CI for sigma, last fold
    y, expected = fold_inputs(y_wide, n_wide, 2022)
    best = fits[-1]["loglik"]
    profile = []
    for sigma in np.exp(np.linspace(np.log(0.01), np.log(1.0), 25)):
        _, loglik, _, _, _ = fit_rw(y, expected, fixed_sigma=sigma)
        profile.append({"sigma": sigma, "deviance_from_max": 2 * (best - loglik)})
    pd.DataFrame(profile).to_csv(f"{OUT}/step3_sigma_profile.csv", index=False)
    print("saved", flush=True)


if __name__ == "__main__":
    main()
