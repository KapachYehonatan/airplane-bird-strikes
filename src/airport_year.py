"""Build the Q1 airport-year table: reported strikes joined to traffic (ATADS) and airport attributes (OurAirports).

Sample: airports in ATADS with operations > 0 in every year of the window. Strikes link to them through
OurAirports: strike `airport_id` (ICAO) -> OurAirports `icao_code` / `gps_code` -> `local_code` = ATADS `locid`.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.filters import filter_rows

PROJECT_DIR = Path(__file__).resolve().parents[1]

# US states and territories as coded in OurAirports `iso_country`
US_COUNTRIES = ["US", "PR", "GU", "VI", "AS", "MP"]
# Palm Beach International is DJT in OurAirports (renamed) but PBI in ATADS
LOCID_ALIASES = {"DJT": "PBI"}

# US Fish & Wildlife Service administrative flyways, by state
FLYWAY_BY_STATE = {
    "Atlantic": ["ME", "NH", "VT", "MA", "RI", "CT", "NY", "NJ", "PA", "DE", "MD", "WV", "VA", "NC", "SC", "GA",
                 "FL", "DC"],
    "Mississippi": ["MN", "WI", "MI", "IA", "IL", "IN", "OH", "MO", "KY", "TN", "AR", "LA", "MS", "AL"],
    "Central": ["ND", "SD", "NE", "KS", "OK", "TX", "MT", "WY", "CO", "NM"],
    "Pacific": ["WA", "OR", "CA", "NV", "ID", "UT", "AZ", "AK"],
}
# States split by the Continental Divide: airports west of this longitude are in the Pacific flyway (approximation)
DIVIDE_LONGITUDE = {"MT": -112.3, "WY": -108.0, "CO": -106.5, "NM": -107.5}

# Traffic mix: shares of total operations (they sum to 1)
TRAFFIC_MIX = {
    "air_carrier_share": "itinerant_air_carrier",
    "air_taxi_share": "itinerant_air_taxi",
    "general_aviation_share": "itinerant_general_aviation",
    "military_share": "itinerant_military",
    "local_share": "local_total",
}


def assign_flyway(state, longitude):
    """Assign each airport to a migratory flyway from its state (and longitude in states split by the Divide).

    Args:
        state: Series of two-letter state codes.
        longitude: Series of airport longitudes (degrees).

    Returns:
        Series of flyway names; "None" for Hawaii and the territories.
    """
    state_to_flyway = {state: flyway for flyway, states in FLYWAY_BY_STATE.items() for state in states}
    flyway = state.map(state_to_flyway).fillna("None")
    west_of_divide = longitude < state.map(DIVIDE_LONGITUDE)
    return flyway.mask(west_of_divide, "Pacific")


def load_airport_attributes(path=PROJECT_DIR / "data/raw/ourairports/airports.csv"):
    """Load US airport attributes from OurAirports, one row per FAA location ID.

    Args:
        path: Path to the OurAirports airports.csv file.

    Returns:
        Dataframe indexed by locid with icao, name, state, area, flyway, latitude, longitude and elevation_ft.
    """
    raw = pd.read_csv(path, low_memory=False)
    us = raw[raw["iso_country"].isin(US_COUNTRIES) & raw["local_code"].notna()].copy()
    us["locid"] = us["local_code"].replace(LOCID_ALIASES)
    # ICAO code as used in the strike data: the official ICAO code, else the GPS code, else the OurAirports ident
    us["icao"] = us["icao_code"].fillna(us["gps_code"]).fillna(us["ident"])
    us["state"] = us["iso_region"].str.split("-").str[1].where(us["iso_country"].eq("US"))

    # Area: contiguous US, Alaska, Hawaii or a territory
    us["area"] = np.select([us["iso_country"].ne("US"), us["state"].eq("AK"), us["state"].eq("HI")],
                           ["Territory", "Alaska", "Hawaii"], default="Contiguous US")
    us["flyway"] = assign_flyway(us["state"].fillna(""), us["longitude_deg"])
    us = us.rename(columns={"latitude_deg": "latitude", "longitude_deg": "longitude"})
    columns = ["icao", "name", "state", "area", "flyway", "latitude", "longitude", "elevation_ft"]
    # Some FAA IDs appear more than once (closed or duplicate entries); keep the first
    return us.drop_duplicates("locid").set_index("locid")[columns]


def build_airport_year(df_strikes, df_traffic, airports, years, filter_log):
    """Count reported strikes per airport-year and join traffic and airport attributes.

    Args:
        df_strikes: Cleaned strikes (incident_year, airport_id, raw_row_id).
        df_traffic: ATADS airport-year operations (year, locid and operation columns).
        airports: Airport attributes from load_airport_attributes.
        years: Years of the window, e.g. range(2016, 2024).
        filter_log: List that receives one dict per filter call.

    Returns:
        One row per sample airport-year with strikes, operations, traffic-mix shares and airport attributes.
    """
    years = list(years)

    # Sample: airports with operations in every year of the window
    traffic = filter_rows(df_traffic, df_traffic["year"].isin(years), "Traffic: years in the window", filter_log)
    years_with_ops = traffic[traffic["total_operations"] > 0].groupby("locid")["year"].transform("nunique")
    traffic = filter_rows(traffic, years_with_ops.reindex(traffic.index).eq(len(years)),
                          "Traffic: airports with operations in every year", filter_log)
    missing = set(traffic["locid"]) - set(airports.index)
    if missing:
        raise ValueError(f"Sample airports missing from OurAirports: {sorted(missing)}")

    # Link strikes to sample airports
    strikes = filter_rows(df_strikes, df_strikes["incident_year"].isin(years), "Strikes: years in the window",
                          filter_log)
    strikes = filter_rows(strikes, strikes["airport_id"].notna(), "Strikes: airport known", filter_log)
    sample = airports.loc[sorted(set(traffic["locid"]))]
    icao_to_locid = pd.Series(sample.index, index=sample["icao"])
    locid = strikes["airport_id"].map(icao_to_locid)
    strikes = filter_rows(strikes.assign(locid=locid), locid.notna(), "Strikes: linked to a sample airport",
                          filter_log)

    # One row per airport-year; years without a linked strike get 0
    counts = strikes.groupby(["locid", "incident_year"]).size().rename("strikes").reset_index()
    counts = counts.rename(columns={"incident_year": "year"})
    airport_year = traffic.merge(counts, on=["locid", "year"], how="left")
    airport_year["strikes"] = airport_year["strikes"].fillna(0).astype("int64")

    # Rates and traffic mix (shares of total operations)
    airport_year["rate_per_10k"] = airport_year["strikes"] / airport_year["total_operations"] * 1e4
    airport_year["log_operations"] = np.log(airport_year["total_operations"])
    for share, column in TRAFFIC_MIX.items():
        airport_year[share] = airport_year[column] / airport_year["total_operations"]
    airport_year = airport_year.join(sample.drop(columns="icao"), on="locid")
    return airport_year.sort_values(["locid", "year"]).reset_index(drop=True)
