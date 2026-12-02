"""Build the Q3 table: airplane strike reports with a reported repair cost, the log-cost outcome and grouped features.

Q3 builds models on 1990-2023 and keeps January 2024 - August 2026 as its one-time holdout (project CLAUDE.md).
"""
import numpy as np
import pandas as pd

from src.damage_data import AIRBORNE_GROUPS, PHASE_GROUP
from src.filters import filter_rows

BUILD_YEARS = (1990, 2023)
COST_COL = "cost_repairs_infl_adj"

# Operator codes that are owner types or public agencies rather than named commercial operators
OPERATOR_TYPE = {"BUS": "business", "PVT": "private", "GOV": "government", "USCBP": "government", "USCG": "government"}


def build_cost_table(df_strikes, filter_log, years=BUILD_YEARS):
    """Keep airplane strikes with a repair cost > 0 in the given years and add the outcome and grouped features.

    Args:
        df_strikes: Cleaned strikes (incident_year, ac_class, cost_repairs_infl_adj, opid, phase_of_flight, ...).
        filter_log: List that receives one dict per filter call.
        years: First and last year to keep (default: the Q3 build years 1990-2023).

    Returns:
        One row per report with `log_cost`, `operator_type`, `phase_group` and `airborne` added.
    """
    df = filter_rows(df_strikes, df_strikes["incident_year"].between(*years),
                     f"Q3: years {years[0]}-{years[1]}", filter_log)
    df = filter_rows(df, df["ac_class"].eq("A"), "Q3: airplanes", filter_log)
    df = filter_rows(df, df[COST_COL].gt(0), "Q3: repair cost reported (> 0)", filter_log)
    df = df.copy()
    df["log_cost"] = np.log(df[COST_COL])
    df["operator_type"] = df["opid"].map(OPERATOR_TYPE).fillna("airline/other")
    df["phase_group"] = df["phase_of_flight"].map(PHASE_GROUP).fillna("unknown")
    df["airborne"] = df["phase_group"].isin(AIRBORNE_GROUPS)
    return df.reset_index(drop=True)
