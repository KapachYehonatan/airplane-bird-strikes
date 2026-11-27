"""Tests for src/filters.py and src/proportions.py."""
import pandas as pd
import pytest

from src.filters import drop_holdout, filter_rows
from src.proportions import share_with_ci


def test_filter_rows_keeps_rows_and_logs_counts():
    df = pd.DataFrame({"raw_row_id": [0, 1, 2, 3], "year": [2015, 2016, 2020, 2026]})
    filter_log = []
    result = filter_rows(df, df["year"].between(2016, 2025), "2016-2025 window", filter_log)
    assert result["raw_row_id"].tolist() == [1, 2]
    assert filter_log == [{"reason": "2016-2025 window", "rows_before": 4, "rows_after": 2, "rows_dropped": 2}]


def test_filter_rows_treats_missing_mask_as_drop():
    df = pd.DataFrame({"raw_row_id": [0, 1], "height": [100.0, None]})
    filter_log = []
    result = filter_rows(df, df["height"].notna() & (df["height"] > 0), "known height", filter_log)
    assert result["raw_row_id"].tolist() == [0]


def test_drop_holdout_removes_2024_onward():
    df = pd.DataFrame({"raw_row_id": [0, 1, 2, 3], "incident_year": [2016, 2023, 2024, 2026]})
    filter_log = []
    result = drop_holdout(df, filter_log)
    assert result["raw_row_id"].tolist() == [0, 1]
    assert filter_log[0]["rows_dropped"] == 2


def test_share_with_ci():
    df = pd.DataFrame({"size": ["Small"] * 4 + ["Large"] * 2, "damaged": [True, False, False, False, True, True]})
    result = share_with_ci(df, "size", "damaged")
    assert result.loc["Small", "n"] == 4
    assert result.loc["Small", "share"] == pytest.approx(0.25)
    assert result.loc["Large", "share"] == 1.0
    # Wilson interval contains the share and stays inside [0, 1]
    assert (result["ci_low"] <= result["share"]).all() and (result["share"] <= result["ci_high"]).all()
    assert result["ci_high"].max() <= 1.0
