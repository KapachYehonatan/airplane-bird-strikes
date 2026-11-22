"""Tests for the cleaning steps in src/cleaning.py, on small hand-made dataframes."""
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from src.cleaning import (
    add_hour,
    add_species_known,
    apply_ordered_categories,
    blanks_to_missing,
    clean_strikes,
    codes_to_integers,
    decimals_to_float,
    describe_changes,
    drop_duplicate_strikes,
    drop_empty_and_constant_columns,
    label_damage_levels,
    remove_implausible_values,
    unknown_codes_to_missing,
)


def test_decimals_to_float():
    df = pd.DataFrame({"cost": [Decimal("1500.50"), None]})
    result = decimals_to_float(df, decimal_cols=["cost"])
    assert result["cost"].dtype == float
    assert result["cost"].iloc[0] == 1500.5
    assert np.isnan(result["cost"].iloc[1])


def test_blanks_to_missing_strips_text_and_keeps_other_values():
    df = pd.DataFrame({"sky": ["", "   ", " No Cloud ", None], "height": [0.0, 10.0, 20.0, 30.0]})
    result = blanks_to_missing(df)
    assert result["sky"].isna().tolist() == [True, True, False, True]
    assert result["sky"].iloc[2] == "No Cloud"
    assert result["height"].tolist() == [0.0, 10.0, 20.0, 30.0]


def test_drop_empty_and_constant_columns():
    df = pd.DataFrame({"empty": [None, None], "constant": ["REDACTED"] * 2, "useful": ["a", "b"]})
    result = drop_empty_and_constant_columns(df)
    assert result.columns.tolist() == ["useful"]


def test_unknown_codes_to_missing_only_touches_listed_codes():
    df = pd.DataFrame({"airport": ["UNKNOWN", "DENVER INTL AIRPORT"], "precipitation": ["None", "Rain"]})
    result = unknown_codes_to_missing(df, unknown_codes={"airport": ["UNKNOWN"]})
    assert result["airport"].isna().tolist() == [True, False]
    assert result["precipitation"].tolist() == ["None", "Rain"]


def test_drop_duplicate_strikes_keeps_specific_species():
    df = pd.DataFrame({"index_nr": [1, 2, 2], "species": ["Gulls", "Squirrels", "Tree squirrels"]})
    result = drop_duplicate_strikes(df)
    assert result["index_nr"].is_unique
    assert result.loc[result["index_nr"] == 2, "species"].item() == "Tree squirrels"


def test_codes_to_integers():
    df = pd.DataFrame({"num_engs": ["2", None, "4"]})
    result = codes_to_integers(df, integer_cols=["num_engs"])
    assert str(result["num_engs"].dtype) == "Int64"
    assert result["num_engs"].tolist() == [2, pd.NA, 4]


def test_add_hour():
    df = pd.DataFrame({"time": ["09:41", "23:05", "0:30", None]})
    result = add_hour(df)
    assert result["hour"].tolist() == [9, 23, 0, pd.NA]


def test_damage_levels_are_labelled_and_unordered():
    df = pd.DataFrame({"damage_level": ["N", "M?", "M", "S", "D", None]})
    damage = label_damage_levels(df)["damage_level"]
    assert damage.tolist()[:5] == ["none", "undetermined", "minor", "substantial", "destroyed"]
    assert damage.isna().iloc[5]
    # "undetermined" means damaged with unknown extent, so the levels must not be ordered
    assert not damage.cat.ordered
    assert damage.cat.categories.tolist() == ["none", "minor", "substantial", "destroyed", "undetermined"]


def test_size_is_ordered():
    df = pd.DataFrame({"size": ["Large", "Small", None]})
    size = apply_ordered_categories(df, ordered_categories={"size": ["Small", "Medium", "Large"]})["size"]
    assert size.cat.ordered
    assert size.cat.codes.tolist() == [2, 0, -1]


def test_add_species_known():
    df = pd.DataFrame({"species": ["Mourning dove", "Unknown bird - small", "Unknown terrestrial mammal", None]})
    result = add_species_known(df)
    assert result["species_known"].tolist() == [True, False, False, False]


def test_remove_implausible_values():
    df = pd.DataFrame({"speed": [140.0, 600.0, 1000.0]})
    result = remove_implausible_values(df, plausible_max={"speed": 600})
    assert result["speed"].isna().tolist() == [False, False, True]


def test_describe_changes_counts_dropped_rows_columns_and_new_missing():
    df_before = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": ["x", "y", "z"]})
    df_after = df_before.drop(index=0).drop(columns="b").assign(a=[np.nan, 3.0])
    changes = pd.DataFrame(describe_changes(df_before, df_after, "test_step"))
    counts = changes.set_index("change")["count"]
    assert counts["rows dropped"] == 1
    assert counts["column dropped (non-missing values lost)"] == 3
    assert counts["values set to missing"] == 1
    assert (changes["rows_after"] == 2).all()


@pytest.fixture
def raw_strikes():
    """A tiny raw STRIKE_REPORTS table with every column the cleaning steps use."""
    return pd.DataFrame({
        "INDEX_NR": [10, 20, 20, 30],
        "TIME": ["08:15", "", "17:40", "  "],
        "AIRPORT": ["DENVER INTL AIRPORT", "UNKNOWN", "UNKNOWN", "ORLANDO INTL"],
        "AIRPORT_ID": ["KDEN", "ZZZZ", "ZZZZ", "KMCO"],
        "AIRCRAFT": ["A-320", "UNKNOWN", "UNKNOWN", "B-737-800"],
        "OPERATOR": ["UNITED AIRLINES", "UNKNOWN", "UNKNOWN", "SOUTHWEST AIRLINES"],
        "OPID": ["UAL", "UNK", "UNK", "SWA"],
        "PHASE_OF_FLIGHT": ["Approach", "", "", "Climb"],
        "WARNED": ["Yes", "Unknown", "Unknown", "No"],
        "AOS": [Decimal("2"), None, None, None],
        "COST_REPAIRS": [Decimal("5000"), None, None, None],
        "COST_OTHER": [None, None, None, None],
        "COST_REPAIRS_INFL_ADJ": [Decimal("7000"), None, None, None],
        "COST_OTHER_INFL_ADJ": [None, None, None, None],
        "AC_MASS": ["4", "", "", "3"],
        "NUM_ENGS": ["2", "", "", "4"],
        "DAMAGE_LEVEL": ["M", "", "", "N"],
        "SIZE": ["Medium", "Small", "Small", ""],
        "NUM_SEEN": ["2-10", "", "", "1"],
        "NUM_STRUCK": ["1", "2-10", "2-10", "1"],
        "SPECIES": ["Gulls", "Squirrels", "Tree squirrels", "Unknown bird - small"],
        "HEIGHT": [200.0, 0.0, 0.0, np.nan],
        "SPEED": [140.0, np.nan, np.nan, 1000.0],
        "INCIDENT_LATITUDE": [None, None, None, None],
        "REPORTED_NAME": ["REDACTED"] * 4,
    })


def test_clean_strikes_keeps_key_to_raw_rows(raw_strikes):
    df_clean, cleaning_log = clean_strikes(raw_strikes)

    # Each cleaned row links back to the raw row it came from
    assert df_clean["raw_row_id"].tolist() == [0, 2, 3]
    linked_raw = raw_strikes.iloc[df_clean["raw_row_id"]]
    assert (linked_raw["INDEX_NR"].values == df_clean["index_nr"].values).all()

    # The log records the duplicate drop and the implausible speed
    dropped = cleaning_log.query("step == 'drop_duplicate_strikes'")
    assert dropped["count"].item() == 1
    speed_fix = cleaning_log.query("step == 'remove_implausible_values' and column == 'speed'")
    assert speed_fix["count"].item() == 1
    assert cleaning_log["rows_after"].iloc[-1] == len(df_clean)
