"""Tests for src/cost_data.py."""
import numpy as np
import pandas as pd

from src.cost_data import build_cost_table


def make_strikes():
    return pd.DataFrame({
        "raw_row_id": [0, 1, 2, 3, 4, 5],
        "incident_year": [1995, 2010, 2023, 2024, 2010, 2010],
        "ac_class": ["A", "A", "A", "A", "B", "A"],
        "cost_repairs_infl_adj": [1000.0, np.nan, 50.0, 2000.0, 3000.0, 0.0],
        "opid": ["BUS", "UAL", "USCG", "PVT", "BUS", None],
        "phase_of_flight": ["Climb", "Taxi", None, "Approach", "Climb", "Climb"],
    })


def test_build_cost_table_keeps_costed_airplanes_in_build_years():
    filter_log = []
    df = build_cost_table(make_strikes(), filter_log)
    # Drops: 2024 (holdout), helicopter, missing cost, zero cost
    assert df["raw_row_id"].tolist() == [0, 2]
    assert [entry["rows_dropped"] for entry in filter_log] == [1, 1, 2]
    assert np.allclose(df["log_cost"], np.log([1000.0, 50.0]))
    assert df["operator_type"].tolist() == ["business", "government"]
    assert df["phase_group"].tolist() == ["climb/departure", "unknown"]
    assert df["airborne"].tolist() == [True, False]
