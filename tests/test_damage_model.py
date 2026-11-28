"""Tests for src/damage_model.py and the grouped bootstrap in src/scoring.py."""
import numpy as np
import pandas as pd
import pytest

from src.damage_model import add_model_columns, log_loss_rows, predict_glmm
from src.scoring import grouped_bootstrap


def make_reports():
    return pd.DataFrame({
        "index_nr": [1, 2, 3, 4],
        "size": pd.Categorical(["Small", None, "Large", "Medium"]),
        "height": [0.0, 250.0, np.nan, 20000.0],
        "airborne": [False, True, True, True],
        "ac_mass": pd.array([4, 1, pd.NA, 5], dtype="Int64"),
        "num_struck": pd.Categorical(["1", "11-100", "More than 100", None]),
        "time_of_day": ["Day", None, "Night", "Dusk"],
        "incident_year": [2016, 2020, 2025, 2025],
        "incident_month": [1, 6, 12, 9],
        "operator": ["SOUTHWEST AIRLINES", None, "BUSINESS", "BUSINESS"],
        "airport_id": ["KDEN", None, "KDEN", "KSLC"],
        "damage": [0, 1, 0, 1],
    })


def test_add_model_columns_codes_levels():
    df = add_model_columns(make_reports())
    # Non-airborne reports share the 0-100 ft reference band; airborne height unknown is its own level
    assert df["height_band"].tolist() == ["0-100", "101-500", "airborne unknown", ">10000"]
    assert df["size_level"].tolist() == ["Small", "Unknown", "Large", "Medium"]
    assert df["mass_level"].tolist() == ["4", "1", "Unknown", "5"]
    assert df["struck_level"].tolist() == ["1", "11+", "11+", "Unknown"]
    assert df["operator_group"].tolist() == ["SOUTHWEST AIRLINES", "MISSING", "BUSINESS", "BUSINESS"]
    assert df["group"].tolist() == ["KDEN", "no airport 2", "KDEN", "KSLC"]


def test_predict_glmm_uses_zero_for_unseen_levels():
    import patsy
    data = pd.DataFrame({"species": ["Robin", "New bird"], "damage": [0, 1]})
    design_info = patsy.dmatrices("damage ~ 1", data, return_type="dataframe")[1].design_info
    fitted = {"beta": pd.Series([np.log(0.25)]), "design_info": design_info,
              "effects": {"species": pd.DataFrame({"mean": [np.log(3.0)]}, index=["Robin"])}}
    odds = predict_glmm(fitted, data) / (1 - predict_glmm(fitted, data))
    assert odds == pytest.approx([0.75, 0.25])


def test_fit_glmm_recovers_simulated_effects():
    from src.damage_model import fit_glmm
    rng = np.random.default_rng(0)
    n, groups = 6000, 40
    g = rng.integers(0, groups, n)
    u = rng.normal(0, 0.8, groups)
    x = rng.integers(0, 2, n)
    eta = -1.5 + 1.0 * x + u[g]
    data = pd.DataFrame({"damage": rng.binomial(1, 1 / (1 + np.exp(-eta))), "x": x.astype(str), "g": g.astype(str)})
    fitted = fit_glmm(data, "damage ~ C(x)", {"g": "g"})
    assert fitted["beta"].iloc[1] == pytest.approx(1.0, abs=0.15)
    assert fitted["taus"]["g"] == pytest.approx(0.8, abs=0.25)
    assert np.corrcoef(fitted["effects"]["g"].loc[[str(i) for i in range(groups)], "mean"], u)[0, 1] > 0.8


def test_log_loss_rows():
    assert log_loss_rows(np.array([1, 0]), np.array([0.5, 0.5])) == pytest.approx([np.log(2), np.log(2)])


def test_grouped_bootstrap_identical_predictions():
    y = np.array([0, 1, 0, 1, 0, 0])
    p = np.array([0.2, 0.7, 0.1, 0.6, 0.3, 0.2])
    result = grouped_bootstrap(y, p, p, ["a", "a", "b", "b", "c", "c"], n_boot=50, n_boot_auc=10)
    assert result["diff"] == 0 and result["p"] == 1.0
