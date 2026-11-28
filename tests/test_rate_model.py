"""Tests for src/rate_model.py and src/scoring.py."""
import numpy as np
import pandas as pd
import pytest

from src.rate_model import GRID, SIGMA_EB, initial_mass, nb_logpmf, predictive_pmf, transition
from src.scoring import holm_adjust, paired_bootstrap, poisson_deviance, poisson_pmf, score_pmf


def test_initial_mass_is_a_distribution_with_mean_one():
    mass = initial_mass(2.0)
    assert mass.sum() == pytest.approx(1.0)
    assert mass @ GRID == pytest.approx(1.0, rel=1e-3)


def test_transition_rows_sum_to_one_and_tiny_sigma_is_identity():
    trans = transition(0.2)
    assert np.allclose(trans.sum(axis=1), 1.0)
    assert np.allclose(np.diag(transition(SIGMA_EB)), 1.0)


def test_nb_logpmf_matches_poisson_for_large_psi():
    from scipy import stats
    assert np.exp(nb_logpmf(3, 2.0, 1e8)) == pytest.approx(stats.poisson.pmf(3, 2.0), rel=1e-5)


def test_predictive_pmf_mean_is_theta_times_exposure():
    weights = np.zeros(len(GRID))
    weights[np.argmin(np.abs(GRID - 2.0))] = 1.0
    pmf = predictive_pmf(weights, mu0=5.0, psi=50.0)
    theta = GRID[np.argmin(np.abs(GRID - 2.0))]
    assert np.sum(np.arange(len(pmf)) * pmf) == pytest.approx(theta * 5.0, rel=1e-6)


def test_crps_of_a_point_forecast_is_the_absolute_error():
    assert score_pmf(poisson_pmf(0, 4), 4)["crps"] == pytest.approx(4.0)
    pmf = np.array([0.0, 0.0, 1.0, 0.0])
    assert score_pmf(pmf, 0)["crps"] == pytest.approx(2.0)


def test_central_interval_bounds():
    pmf = np.full(100, 0.01)
    result = score_pmf(pmf, 50)
    assert (result["low"], result["high"]) == (2, 97)
    assert result["covered"]


def test_poisson_deviance():
    assert poisson_deviance(0, 2.0) == pytest.approx(4.0)
    assert poisson_deviance(3, 3.0) == 0.0
    assert np.isinf(poisson_deviance(1, 0.0))


def test_paired_bootstrap_of_identical_scores_is_zero():
    scores = pd.Series([1.0, 2.0, 3.0], index=["A", "B", "C"])
    result = paired_bootstrap(scores, scores, n_folds=1, n_boot=100)
    assert result["diff"] == 0 and result["p"] == 1.0


def test_holm_adjust():
    assert holm_adjust([0.01, 0.04, 0.03]).tolist() == pytest.approx([0.03, 0.06, 0.06])
