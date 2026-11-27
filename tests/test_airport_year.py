"""Tests for src/airport_year.py."""
import pandas as pd

from src.airport_year import assign_flyway, build_airport_year


def make_traffic():
    """Two years for three airports; CCC has no operations in 2017."""
    rows = []
    for locid, ops_2017 in [("AAA", 1000), ("PBI", 2000), ("CCC", 0)]:
        for year, ops in [(2016, 1000), (2017, ops_2017)]:
            rows.append({"year": year, "locid": locid, "itinerant_air_carrier": ops // 2,
                         "itinerant_air_taxi": 0, "itinerant_general_aviation": ops // 2,
                         "itinerant_military": 0, "local_total": 0, "total_operations": ops})
    return pd.DataFrame(rows)


def make_airports():
    return pd.DataFrame({"icao": ["KAAA", "KDJT", "KCCC"], "state": ["CO", "FL", "TX"],
                         "area": "Contiguous US", "flyway": ["Central", "Atlantic", "Central"],
                         "latitude": 0.0, "longitude": 0.0, "elevation_ft": 0.0},
                        index=pd.Index(["AAA", "PBI", "CCC"], name="locid"))


def test_build_airport_year_links_strikes_and_fills_zeros():
    strikes = pd.DataFrame({
        "raw_row_id": range(6),
        "incident_year": [2016, 2016, 2017, 2016, 2017, 2015],
        "airport_id": ["KAAA", "KAAA", "KDJT", "KCCC", None, "KAAA"],
    })
    filter_log = []
    result = build_airport_year(strikes, make_traffic(), make_airports(), range(2016, 2018), filter_log)

    # CCC is dropped (no operations in 2017); PBI is linked through its strike ID KDJT
    assert sorted(result["locid"].unique()) == ["AAA", "PBI"]
    counts = result.set_index(["locid", "year"])["strikes"]
    assert counts.to_dict() == {("AAA", 2016): 2, ("AAA", 2017): 0, ("PBI", 2016): 0, ("PBI", 2017): 1}
    assert result.loc[0, "rate_per_10k"] == 20.0
    assert result.loc[0, "air_carrier_share"] == 0.5
    assert filter_log[-1]["reason"] == "Strikes: linked to a sample airport"


def test_assign_flyway_splits_states_at_the_divide():
    state = pd.Series(["CO", "CO", "HI", "FL"])
    longitude = pd.Series([-108.5, -104.7, -157.9, -80.1])
    assert assign_flyway(state, longitude).tolist() == ["Pacific", "Central", "None", "Atlantic"]
