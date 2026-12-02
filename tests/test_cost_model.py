"""Tests for src/cost_model.py."""
import numpy as np
import pandas as pd

from src.cost_model import add_cost_model_columns, crps_empirical, fit_mixed, predict_mixed


def make_cost_table():
    return pd.DataFrame({
        "index_nr": [1, 2, 3, 4],
        "incident_year": [1995, 2016, 2024, 2010],
        "incident_month": [1, 6, 3, 12],
        "size": ["Small", None, "Large", "Medium"],
        "height": [0.0, 500.0, np.nan, 50.0],
        "airborne": [False, True, True, False],
        "ac_mass": pd.array([1, None, 5, 3], dtype="Int64"),
        "num_struck": ["1", np.nan, "2-10", "1"],
        "time_of_day": ["Day", None, "Night", "Dusk"],
        "operator": ["BUSINESS", "UAL", None, "DAL"],
        "airport_id": ["KABC", None, "KDEF", "KABC"],
        "type_eng": ["A", "D", "C", "D"],
        "phase_group": ["ground", "climb/departure", "approach/descent", "ground"],
    })


def test_add_cost_model_columns_levels():
    df = add_cost_model_columns(make_cost_table())
    assert df["mass"].tolist() == ["1", "4", "5", "3"]
    assert df["mass_class"].tolist() == ["1", "4-5", "4-5", "3"]
    assert df["engine"].tolist() == ["piston", "jet", "turboprop", "jet"]
    assert df["struck"].tolist() == ["1", "1", "2-10", "1"]
    # Holdout years share the last era
    assert df["era"].tolist() == ["1990-99", "2016+", "2016+", "2010-15"]
    # Ground phase and class 4-5 are the interaction reference
    assert df["phase_mass"].tolist() == ["ref", "ref", "ref", "ref"]
    assert add_cost_model_columns(make_cost_table().assign(phase_group="en route/local"))["phase_mass"].tolist() == [
        "en route/local|1", "ref", "ref", "en route/local|3"]


def test_crps_empirical_matches_definition():
    rng = np.random.default_rng(0)
    residuals, errors = rng.normal(size=50), rng.normal(size=7) * 2
    # CRPS = E|X - y| - E|X - X'| / 2 for X uniform on the residuals
    expected = (np.abs(residuals[None, :] - errors[:, None]).mean(axis=1)
                - np.abs(residuals[:, None] - residuals[None, :]).mean() / 2)
    assert np.allclose(crps_empirical(errors, residuals), expected)


def test_fit_mixed_recovers_simulated_model():
    rng = np.random.default_rng(1)
    n = 3000
    df = pd.DataFrame({"x": rng.choice(["a", "b"], n), "aircraft": rng.integers(0, 60, n).astype(str),
                       "species": rng.integers(0, 40, n).astype(str)})
    aircraft_effect = pd.Series(rng.normal(0, 0.5, 60), index=np.arange(60).astype(str))
    species_effect = pd.Series(rng.normal(0, 0.5, 40), index=np.arange(40).astype(str))
    df["log_cost"] = (10 + 1.0 * (df["x"] == "b") + df["aircraft"].map(aircraft_effect) + df["species"].map(species_effect)
                      + rng.normal(0, 1, n))
    fit = fit_mixed(df, "log_cost ~ C(x)")
    assert fit["converged"]
    assert abs(fit["beta"][1] - 1.0) < 0.1
    assert abs(fit["sigma"] - 1.0) < 0.05
    assert np.all(np.abs(fit["tau"] - 0.5) < 0.2)
    # Unseen levels get no random effect
    new = pd.DataFrame({"x": ["a"], "aircraft": ["unseen"], "species": ["unseen"]})
    assert np.isclose(predict_mixed(fit, new)[0], fit["beta"][0])
