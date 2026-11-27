"""Q1 Step 2: discounted EB (older years weighted lambda^(T-t)), lambda chosen by inner one-step-ahead log score."""
import sys
import time

import numpy as np
import pandas as pd
from scipy import optimize
from scipy.special import logsumexp

OUT = "C:/Users/Yonatan/AppData/Local/Temp/claude/9919beaa12ed540b/cfe40b98-1fce-44d0-96d4-670cc1e7c8b4/scratchpad"
ROOT = "C:/Projects/bird-strike-risk"
sys.path.insert(0, OUT)
sys.path.insert(0, ROOT)
from step1_baselines import GRID, LOG_STEP, gamma_logpdf, nb_logpmf
from diag_eb import predictive
from src.airport_year import build_airport_year, load_airport_attributes
from src.filters import drop_holdout

ORIGINS = range(2018, 2023)
LAMBDAS = np.round(np.arange(0.40, 1.0001, 0.05), 2)


def weighted_loglik(y, expected, psi, weights):
    """Sum over years of weight_t * log NB(y_it; theta * E_it, psi) -> (airports, grid)."""
    mu = expected[:, :, None] * GRID[None, None, :]
    return (nb_logpmf(y[:, :, None], mu, psi) * weights[None, :, None]).sum(axis=1)


def log_joint(log_params, y, expected, weights):
    k, psi = np.exp(log_params)
    return weighted_loglik(y, expected, psi, weights) + gamma_logpdf(GRID, k)[None, :] + LOG_STEP[None, :]


def fit_discounted(y, expected, weights, x0=(0.0, np.log(10.0))):
    """(k, psi) by maximum discounted marginal likelihood; posterior weights over the theta grid."""
    result = optimize.minimize(lambda p: -logsumexp(log_joint(p, y, expected, weights), axis=1).sum(),
                               x0=np.asarray(x0), method="L-BFGS-B")
    joint = log_joint(result.x, y, expected, weights)
    post = np.exp(joint - logsumexp(joint, axis=1, keepdims=True))
    k, psi = np.exp(result.x)
    return k, psi, post, result


def fit_years(y_wide, n_wide, years, lam, x0=(0.0, np.log(10.0))):
    rate = y_wide[years].sum() / n_wide[years].sum()
    y = y_wide[years].to_numpy(float)
    expected = (n_wide[years] * rate).to_numpy()
    weights = lam ** (years[-1] - np.array(years, dtype=float))
    k, psi, post, result = fit_discounted(y, expected, weights, x0)
    return k, psi, post, rate, result


def log_predictive(post, mu0, psi, y_next):
    """Log predictive probability of each airport's next-year count."""
    return logsumexp(np.log(post + 1e-300) + nb_logpmf(y_next[:, None], mu0[:, None] * GRID[None, :], psi), axis=1)


def main():
    log = []
    strikes = drop_holdout(pd.read_parquet(f"{ROOT}/data/processed/strikes_clean.parquet",
                                           columns=["raw_row_id", "incident_year", "airport_id"]), log)
    traffic = drop_holdout(pd.read_parquet(f"{ROOT}/data/processed/atads_airport_year.parquet"), log, year_col="year")
    ay = build_airport_year(strikes, traffic, load_airport_attributes(), range(2016, 2024), log)
    y_wide = ay.pivot(index="locid", columns="year", values="strikes")
    n_wide = ay.pivot(index="locid", columns="year", values="total_operations").astype(float)

    rows, fits, profiles = [], [], []
    for origin in ORIGINS:
        start = time.time()
        # Inner one-step-ahead log score for each lambda (training years only)
        for lam in LAMBDAS:
            total, x0 = 0.0, (0.0, np.log(10.0))
            for s in range(2017, origin):
                k, psi, post, rate, result = fit_years(y_wide, n_wide, list(range(2016, s + 1)), lam, x0)
                x0 = result.x
                mu0 = (rate[s] * n_wide[s + 1]).to_numpy()
                total += log_predictive(post, mu0, psi, y_wide[s + 1].to_numpy(float)).sum()
            profiles.append({"origin": origin, "lambda": lam, "inner_log_score": total})
        prof = pd.DataFrame([p for p in profiles if p["origin"] == origin])
        lam_hat = prof.loc[prof.inner_log_score.idxmax(), "lambda"]

        # Final fit on all training years at lambda_hat, then score the test year
        years = list(range(2016, origin + 1))
        k, psi, post, rate, result = fit_years(y_wide, n_wide, years, lam_hat)
        fits.append({"origin": origin, "lambda": lam_hat, "k": k, "psi": psi, "converged": result.success})
        print(f"T={origin}: lambda={lam_hat} k={k:.3f} psi={psi:.3f} converged={result.success} "
              f"({time.time() - start:.0f}s)", flush=True)
        theta = post @ GRID
        expected_last = (n_wide[origin] * rate[origin]).to_numpy()
        for i, locid in enumerate(y_wide.index):
            y_next = int(y_wide.loc[locid, origin + 1])
            pred = predictive(post[i], rate[origin] * n_wide.loc[locid, origin + 1], psi, y_next)
            rows.append({"origin": origin, "test_year": origin + 1, "locid": locid, "y": y_next, "theta": theta[i],
                         "expected_last": expected_last[i], "y_last": y_wide.loc[locid, origin], **pred})
    pd.DataFrame(rows).to_parquet(f"{OUT}/step2_oof.parquet")
    pd.DataFrame(fits).to_csv(f"{OUT}/step2_fits.csv", index=False)
    pd.DataFrame(profiles).to_csv(f"{OUT}/step2_profiles.csv", index=False)
    print("saved")


if __name__ == "__main__":
    main()
