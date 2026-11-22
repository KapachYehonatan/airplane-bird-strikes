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
