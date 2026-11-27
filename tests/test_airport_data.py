"""Tests for src/airport_data.py and the data/metric helpers in src/rate_model.py."""
import numpy as np
import pandas as pd
import pytest

from src.airport_data import assign_flyway, build_airport_year, to_faa_locid
from src.benchmarks import conformal_interval, naive_forecast
from src.rate_model import holm_adjust, interval_score, poisson_deviance, prepare_model_inputs


def test_to_faa_locid_strips_k_and_applies_alias():
    ids = pd.Series(["KDEN", "KDJT", "02C", "PHNL"])
    assert to_faa_locid(ids).tolist() == ["DEN", "PBI", "02C", "PHNL"]


def test_assign_flyway_splits_divide_states_by_longitude():
    state = pd.Series(["CO", "CO", "FL", "AK"])
    longitude = pd.Series([-104.7, -108.5, -80.0, -150.0])  # Denver, Grand Junction, Miami, Anchorage
    assert assign_flyway(state, longitude).tolist()[:3] == ["Central", "Pacific", "Atlantic"]
    assert pd.isna(assign_flyway(state, longitude).iloc[3])


def test_build_airport_year_fills_zero_years_and_drops_out_of_scope():
    years = range(2016, 2026)
    traffic = pd.DataFrame({"year": list(years) * 2, "locid": ["DEN"] * 10 + ["ANC"] * 10, "total_operations": 1000})
    strikes = pd.DataFrame({
        "incident_year": [2016, 2016, 2020, 2018, 2015],
        "airport_id": ["KDEN", "KDEN", "KDEN", "PANC", "KDEN"],
        "state": ["CO", "CO", "CO", "AK", "CO"],
        "airport": "DENVER INTL",
    })
    strikes["raw_row_id"] = range(len(strikes))
    airport_year = build_airport_year(strikes, traffic, filter_log=[])
    assert airport_year["locid"].unique().tolist() == ["DEN"]      # Alaska airport dropped
    assert len(airport_year) == 10                                  # one row per year, zeros included
    assert airport_year.set_index("year")["strikes"].to_dict()[2016] == 2
    assert airport_year["strikes"].sum() == 3                       # 2015 strike outside the window


def test_prepare_model_inputs_centres_air_carrier_change_on_training_years():
    airport_year = pd.DataFrame({
        "locid": ["A"] * 3 + ["B"] * 3, "year": [2016, 2017, 2018] * 2,
        "total_operations": 100, "itinerant_air_carrier": [10, 20, 30, 50, 50, 80], "local_total": [40] * 3 + [10] * 3,
    })
    locations = pd.DataFrame({"flyway": ["Atlantic", "Pacific"]}, index=["A", "B"])
    panel, airports = prepare_model_inputs(airport_year, locations, train_years=[2016, 2017])
    train = panel[panel["year"] <= 2017]
    assert train.groupby("locid")["ac_dev"].mean().abs().max() == pytest.approx(0)
    assert airports.loc["A", "local_z"] > airports.loc["B", "local_z"]
    assert panel["airport_idx"].tolist() == [0, 0, 0, 1, 1, 1]


def test_holm_adjust_matches_hand_calculation():
    # Sorted p: 0.01 x 3 = 0.03; 0.03 x 2 = 0.06; 0.04 x 1 = 0.04 -> raised to 0.06 (monotone)
    assert holm_adjust([0.04, 0.01, 0.03]).tolist() == pytest.approx([0.06, 0.03, 0.06])


def test_naive_forecast_uses_last_rate_and_conformal_interval_brackets_it():
    panel = pd.DataFrame({"locid": ["A"] * 4 + ["B"] * 4, "year": [2016, 2017, 2018, 2019] * 2,
                          "strikes": [10, 12, 8, 11, 0, 1, 2, 1], "total_operations": [1000] * 3 + [2000] + [500] * 4})
    forecast = naive_forecast(panel, origin=2018, horizon=1)
    assert forecast.loc["A", "forecast"] == pytest.approx(8 / 1000 * 2000)
    assert (forecast["low"] <= forecast["forecast"]).all() and (forecast["forecast"] <= forecast["high"]).all()
    low, high = conformal_interval(np.array([0.0]), np.array([-1.0, 0.0, 1.0]))
    assert low[0] == 0 and high[0] >= 1


def test_poisson_deviance_and_interval_score():
    assert poisson_deviance([5, 0], [5, 2]).tolist() == pytest.approx([0.0, 4.0])
    # Inside: score = width; below by 2 with alpha=0.05: width + 40 * 2
    assert interval_score([5, 1], [2, 3], [8, 6]).tolist() == pytest.approx([6.0, 3.0 + 80.0])
