"""Load the FAA ATADS airport-operations export into a tidy airport-year table.

The export comes from https://aspm.faa.gov/opsnet/sys/Airport.asp (Standard Report,
calendar years 2016-2025, grouped by Airport and Date, all facilities, MS Excel output).
It is an HTML table saved with an .xls extension.

Usage:
    python src/load_traffic.py
"""
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]

# ATADS column order after the year and airport columns
OPERATION_COLS = [
    "itinerant_air_carrier", "itinerant_air_taxi", "itinerant_general_aviation", "itinerant_military",
    "itinerant_total", "local_civil", "local_military", "local_total", "total_operations",
]


def load_atads(path):
    """Read the ATADS export and return one row per airport-year.

    Args:
        path: Path to the ATADS export (HTML table with an .xls extension).

    Returns:
        Dataframe with year, locid and the operation counts in OPERATION_COLS.
    """
    raw = pd.read_html(path)[0]
    df = raw.iloc[:, : 2 + len(OPERATION_COLS)]
    df.columns = ["year", "locid"] + OPERATION_COLS

    # Drop the "Sub-Total for <year>" and "Total:" rows
    df = df[pd.to_numeric(df["year"], errors="coerce").notna()].copy()
    df["year"] = df["year"].astype(int)
    # 64-bit so products of counts cannot overflow (numpy's default int is 32-bit on Windows)
    df[OPERATION_COLS] = df[OPERATION_COLS].astype("int64")

    # Validate the external file: unique airport-years and consistent totals
    if df.duplicated(["year", "locid"]).any():
        raise ValueError("ATADS export has duplicate airport-year rows")
    if not (df["itinerant_total"] + df["local_total"]).eq(df["total_operations"]).all():
        raise ValueError("ATADS itinerant + local operations do not add up to total operations")
    return df.reset_index(drop=True)


if __name__ == "__main__":
    df_traffic = load_atads(PROJECT_DIR / "data" / "raw" / "atads_airport_operations.xls")
    output_path = PROJECT_DIR / "data" / "processed" / "atads_airport_year.parquet"
    df_traffic.to_parquet(output_path, index=False)
    print(f"Saved {len(df_traffic):,} airport-years ({df_traffic['locid'].nunique():,} airports, "
          f"{df_traffic['year'].min()}-{df_traffic['year'].max()}) to {output_path}")
