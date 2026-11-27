"""Row filters that record what they drop, so every analysis subset is traceable."""


def filter_rows(df, keep_mask, reason, filter_log):
    """Keep the rows where keep_mask is True and log how many were dropped.

    Args:
        df: Dataframe to filter (keeps its `raw_row_id` column).
        keep_mask: Boolean series aligned with df; True means keep the row.
        reason: Short description of the filter, used in the log.
        filter_log: List that receives one dict per filter call.

    Returns:
        The filtered dataframe.
    """
    keep_mask = keep_mask.fillna(False).astype(bool)
    filter_log.append({
        "reason": reason,
        "rows_before": len(df),
        "rows_after": int(keep_mask.sum()),
        "rows_dropped": int((~keep_mask).sum()),
    })
    return df[keep_mask]


# Final holdout: these incident years stay out of all analysis until each question's final confirmation
HOLDOUT_START_YEAR = 2024


def drop_holdout(df, filter_log, year_col="incident_year"):
    """Remove the holdout years (2024 onward) and log how many rows were dropped.

    Args:
        df: Dataframe with a year column.
        filter_log: List that receives one dict per filter call.
        year_col: Name of the year column.

    Returns:
        The rows from before the holdout.
    """
    return filter_rows(df, df[year_col] < HOLDOUT_START_YEAR,
                       f"Holdout: drop incident years {HOLDOUT_START_YEAR} onward", filter_log)
