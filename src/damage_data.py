"""Build the Q2 table: airplane strike reports with a known damage level, the damage outcome and grouped features.

Q2 builds models on 2016-2025 and keeps Jan-Aug 2026 as its one-time confirmation set (project CLAUDE.md).
"""
import pandas as pd

from src.filters import filter_rows

# Any damage: the FAA's "indicated damage" levels (minor, substantial, destroyed, or damaged with extent unrecorded)
DAMAGING_LEVELS = ["minor", "substantial", "destroyed", "undetermined"]
BUILD_YEARS = (2016, 2025)
CONFIRMATION_YEAR = 2026

# Flight phases grouped by flight regime
PHASE_GROUP = {
    "Take-off Run": "ground", "Landing Roll": "ground", "Taxi": "ground", "Parked": "ground",
    "Climb": "climb/departure", "Departure": "climb/departure",
    "Approach": "approach/descent", "Descent": "approach/descent", "Arrival": "approach/descent",
    "En Route": "en route/local", "Local": "en route/local",
}
AIRBORNE_GROUPS = ["climb/departure", "approach/descent", "en route/local"]


def build_damage_table(df_strikes, filter_log, years=BUILD_YEARS):
    """Keep airplane strikes with a known damage level in the given years and add the outcome and phase group.

    Args:
        df_strikes: Cleaned strikes (incident_year, damage_level, ac_class, phase_of_flight, ...).
        filter_log: List that receives one dict per filter call.
        years: First and last year to keep (default: the Q2 build years 2016-2025).

    Returns:
        One row per report with `damage` (1 = any damage), `phase_group` and `airborne` added.
    """
    df = filter_rows(df_strikes, df_strikes["incident_year"].between(*years),
                     f"Q2: years {years[0]}-{years[1]}", filter_log)
    df = filter_rows(df, df["damage_level"].notna(), "Q2: damage level known", filter_log)
    df = filter_rows(df, df["ac_class"].eq("A"), "Q2: airplanes", filter_log)
    df = df.copy()
    df["damage"] = df["damage_level"].isin(DAMAGING_LEVELS).astype(int)
    df["phase_group"] = df["phase_of_flight"].map(PHASE_GROUP).fillna("unknown")
    df["airborne"] = df["phase_group"].isin(AIRBORNE_GROUPS)
    return df.reset_index(drop=True)
