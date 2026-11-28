"""Tests for src/damage_data.py."""
import pandas as pd

from src.damage_data import build_damage_table


def test_build_damage_table_filters_and_codes():
    df = pd.DataFrame({
        "raw_row_id": range(6),
        "incident_year": [2016, 2020, 2025, 2026, 2020, 2020],
        "damage_level": ["none", "undetermined", "minor", "none", None, "substantial"],
        "ac_class": ["A", "A", "A", "A", "A", "B"],
        "phase_of_flight": ["Landing Roll", "Climb", None, "Approach", "Approach", "Climb"],
    })
    filter_log = []
    result = build_damage_table(df, filter_log)

    # 2026 (confirmation set), unknown damage and the helicopter are dropped
    assert result["raw_row_id"].tolist() == [0, 1, 2]
    assert result["damage"].tolist() == [0, 1, 1]
    assert result["phase_group"].tolist() == ["ground", "climb/departure", "unknown"]
    assert result["airborne"].tolist() == [False, True, False]
    assert [entry["rows_dropped"] for entry in filter_log] == [1, 1, 1]
