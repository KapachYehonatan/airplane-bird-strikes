"""Build the airport-year table for the strike-rate model: strikes joined to traffic (ATADS) and airport location.

Scope: contiguous-US airports in ATADS with operations in every year 2016-2025. Airports in Alaska, Hawaii and
US territories are excluded because their ICAO codes do not map to FAA IDs by a simple rule.
"""
from pathlib import Path

import pandas as pd

from src.filters import filter_rows

PROJECT_DIR = Path(__file__).resolve().parents[1]
YEARS = list(range(2016, 2026))

# 48 contiguous states + DC
CONTIGUOUS_STATES = [
    "AL", "AR", "AZ", "CA", "CO", "CT", "DC", "DE", "FL", "GA", "IA", "ID", "IL", "IN", "KS", "KY", "LA", "MA",
    "MD", "ME", "MI", "MN", "MO", "MS", "MT", "NC", "ND", "NE", "NH", "NJ", "NM", "NV", "NY", "OH", "OK", "OR",
    "PA", "RI", "SC", "SD", "TN", "TX", "UT", "VA", "VT", "WA", "WI", "WV", "WY",
]
# Palm Beach International is recorded as KDJT (strikes) and DJT (OurAirports) but as PBI in ATADS
STRIKE_ID_ALIASES = {"KDJT": "KPBI"}
OURAIRPORTS_ID_ALIASES = {"DJT": "PBI"}

# US Fish & Wildlife Service administrative flyways, by state
FLYWAY_BY_STATE = {
    "Atlantic": ["ME", "NH", "VT", "MA", "RI", "CT", "NY", "NJ", "PA", "DE", "MD", "WV", "VA", "NC", "SC", "GA", "FL", "DC"],
    "Mississippi": ["MN", "WI", "MI", "IA", "IL", "IN", "OH", "MO", "KY", "TN", "AR", "LA", "MS", "AL"],
    "Central": ["ND", "SD", "NE", "KS", "OK", "TX", "MT", "WY", "CO", "NM"],
    "Pacific": ["WA", "OR", "CA", "NV", "ID", "UT", "AZ"],
}
# States split by the Continental Divide: airports west of this longitude are in the Pacific flyway (approximation)
DIVIDE_LONGITUDE = {"MT": -112.3, "WY": -108.0, "CO": -106.5, "NM": -107.5}


def to_faa_locid(airport_id):
    """Map a contiguous-US ICAO code (K + FAA ID) to the FAA location ID used by ATADS.

    Args:
        airport_id: Series of strike-data airport IDs (e.g. "KDEN", or 3-character FAA IDs).

    Returns:
        Series of FAA location IDs (e.g. "DEN").
    """
    airport_id = airport_id.replace(STRIKE_ID_ALIASES)
    is_k_code = airport_id.str.len().eq(4) & airport_id.str.startswith("K")
    return airport_id.where(~is_k_code, airport_id.str[1:])


def assign_flyway(state, longitude):
    """Assign the migratory flyway from the state, splitting divide states by longitude.

    Args:
        state: Series of two-letter state codes.
        longitude: Series of airport longitudes (degrees).

    Returns:
        Series of flyway names (NaN outside the contiguous US).
    """
    state_to_flyway = {s: flyway for flyway, states in FLYWAY_BY_STATE.items() for s in states}
    flyway = state.map(state_to_flyway)
    divide = state.map(DIVIDE_LONGITUDE)
    return flyway.mask(divide.notna() & (longitude < divide), "Pacific")


def load_airport_locations(path=PROJECT_DIR / "data/raw/ourairports/airports.csv"):
    """Read OurAirports and return state, coordinates, elevation and flyway per FAA location ID.

    Args:
        path: Path to the OurAirports airports.csv file.

    Returns:
        Dataframe indexed by FAA location ID.
    """
    airports = pd.read_csv(path, usecols=["type", "name", "local_code", "iso_country", "iso_region",
                                          "latitude_deg", "longitude_deg", "elevation_ft"])
    airports = airports[(airports["iso_country"] == "US") & airports["local_code"].notna()]
    # Keep the main record when an FAA ID appears more than once
    type_rank = {"large_airport": 0, "medium_airport": 1, "small_airport": 2}
    airports = (airports.assign(rank=airports["type"].map(type_rank).fillna(9))
                .sort_values("rank").drop_duplicates("local_code"))
    airports["local_code"] = airports["local_code"].replace(OURAIRPORTS_ID_ALIASES)
    airports["state"] = airports["iso_region"].str[3:]
    airports["flyway"] = assign_flyway(airports["state"], airports["longitude_deg"])
    return airports.set_index("local_code")[["name", "state", "latitude_deg", "longitude_deg", "elevation_ft", "flyway"]]


def build_airport_year(df_strikes, df_traffic, filter_log):
    """Join yearly strike counts to ATADS operations, one row per airport-year (zero-strike years included).

    Args:
        df_strikes: Cleaned strike reports (from src/cleaning.py).
        df_traffic: ATADS airport-year operations (from src/load_traffic.py).
        filter_log: List that receives one entry per filter (see src/filters.py).

    Returns:
        Airport-year dataframe with strikes, operations and the airport name.
    """
    df = filter_rows(df_strikes, df_strikes["incident_year"].isin(YEARS), "Strikes 2016-2025", filter_log)
    df = filter_rows(df, df["airport_id"].notna(), "Strike airport known", filter_log)
    df = filter_rows(df, df["state"].isin(CONTIGUOUS_STATES), "Contiguous US airports only", filter_log)
    df = df.assign(locid=to_faa_locid(df["airport_id"]))

    # Airports with operations in every year
    df_traffic = df_traffic[df_traffic["year"].isin(YEARS)]
    years_per_airport = df_traffic.groupby("locid")["year"].nunique()
    full_airports = years_per_airport.index[years_per_airport == len(YEARS)]
    df = filter_rows(df, df["locid"].isin(full_airports), "Strike airport in ATADS with all 10 years", filter_log)

    # ATADS airports without any contiguous-US strike are in Alaska, Hawaii or territories
    df_traffic = filter_rows(df_traffic, df_traffic["locid"].isin(df["locid"].unique()),
                             "ATADS airport-years at contiguous-US strike airports", filter_log)

    strike_counts = (df.groupby(["locid", "incident_year"]).size().rename("strikes")
                     .reset_index().rename(columns={"incident_year": "year"}))
    airport_names = df.groupby("locid")["airport"].first().rename("airport_name")
    airport_year = (df_traffic.merge(strike_counts, on=["locid", "year"], how="left")
                    .fillna({"strikes": 0}).merge(airport_names, on="locid", how="left"))
    airport_year["strikes"] = airport_year["strikes"].astype(int)
    if airport_year["strikes"].sum() != len(df):
        raise ValueError("Strike totals in the airport-year table do not match the filtered strikes")
    return airport_year.sort_values(["locid", "year"]).reset_index(drop=True)
