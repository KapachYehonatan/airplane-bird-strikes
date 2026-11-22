"""Clean the raw FAA strike table and log every change it makes.

Cleaning fixes how the data is stored (types, missing-value codes, duplicates), not what it
means for an analysis: no imputation, and rows are only dropped when they are duplicates.
Analysis-specific filters (e.g. excluding unknown airports) belong in each analysis.

Every row keeps `raw_row_id`, its row position in data/raw/strike_reports.parquet,
so any cleaned or filtered row can be traced back to the raw data.

Usage:
    python src/cleaning.py
"""
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]

# Access currency/decimal columns, read as Python Decimal objects
DECIMAL_COLS = ["aos", "cost_repairs", "cost_other", "cost_repairs_infl_adj", "cost_other_infl_adj"]

# Codes the FAA uses for "unknown" in structured columns
UNKNOWN_CODES = {
    "airport": ["UNKNOWN"],
    "airport_id": ["ZZZZ"],
    "aircraft": ["UNKNOWN", "Unknown"],
    "operator": ["UNKNOWN"],
    "opid": ["UNK"],
    "phase_of_flight": ["Unknown"],
    "warned": ["Unknown"],
}

# Numeric codes stored as text (see read_me.xls)
INTEGER_CODE_COLS = ["ac_mass", "num_engs"]

# Damage codes from read_me.xls. "M?" means the aircraft WAS damaged but the extent is unknown,
# so it has no place on the severity scale: damage_level is kept unordered, "undetermined" last.
DAMAGE_LABELS = {"N": "none", "M": "minor", "S": "substantial", "D": "destroyed", "M?": "undetermined"}

COUNT_RANGES = ["1", "2-10", "11-100", "More than 100"]
ORDERED_CATEGORIES = {
    "size": ["Small", "Medium", "Large"],
    "num_seen": COUNT_RANGES,
    "num_struck": COUNT_RANGES,
}

# Physical upper limits; values above them are data-entry errors
PLAUSIBLE_MAX = {
    "height": 40_000,  # feet; highest recorded bird strike is about 37,000 ft
    "speed": 600,  # knots; above the speed civil aircraft fly at
}


def decimals_to_float(df, decimal_cols=DECIMAL_COLS):
    """Convert Decimal-object columns (costs, aircraft-out-of-service hours) to float.

    Args:
        df: Strike dataframe.
        decimal_cols: Columns holding Decimal objects.

    Returns:
        Dataframe with those columns as float.
    """
    df = df.copy()
    df[decimal_cols] = df[decimal_cols].astype(float)
    return df


def blanks_to_missing(df):
    """Strip spaces from text values and turn empty strings into missing values.

    Args:
        df: Strike dataframe.

    Returns:
        Dataframe where blank text is NaN.
    """
    df = df.copy()
    text_cols = df.select_dtypes("object").columns
    stripped = df[text_cols].apply(lambda col: col.str.strip())
    # Keep non-string values (e.g. None) as they were
    df[text_cols] = stripped.where(stripped.notna(), df[text_cols]).mask(stripped.eq(""))
    return df


def drop_empty_and_constant_columns(df):
    """Drop columns with at most one distinct value (fully empty, redacted or constant).

    Args:
        df: Strike dataframe.

    Returns:
        Dataframe without uninformative columns.
    """
    n_unique = df.nunique(dropna=True)
    return df.drop(columns=n_unique[n_unique <= 1].index)


def unknown_codes_to_missing(df, unknown_codes=UNKNOWN_CODES):
    """Replace the FAA's "unknown" codes with missing values.

    Args:
        df: Strike dataframe.
        unknown_codes: Mapping of column name to the codes meaning "unknown".

    Returns:
        Dataframe where unknown codes are NaN.
    """
    df = df.copy()
    for col, codes in unknown_codes.items():
        df[col] = df[col].mask(df[col].isin(codes))
    return df


def drop_duplicate_strikes(df):
    """Keep one row per strike (index_nr).

    In the FAA data, duplicated index_nr rows differ only in species: the generic name
    ("Squirrels") comes first and the specific one ("Tree squirrels") second, so the last is kept.

    Args:
        df: Strike dataframe.

    Returns:
        Dataframe with unique index_nr.
    """
    return df.drop_duplicates(subset="index_nr", keep="last")


def codes_to_integers(df, integer_cols=INTEGER_CODE_COLS):
    """Convert numeric codes stored as text to nullable integers.

    Args:
        df: Strike dataframe.
        integer_cols: Columns holding integer codes as text.

    Returns:
        Dataframe with those columns as Int64.
    """
    df = df.copy()
    for col in integer_cols:
        df[col] = pd.to_numeric(df[col]).astype("Int64")
    return df


def add_hour(df):
    """Add the hour of the strike (0-23) parsed from the "HH:MM" time column.

    Args:
        df: Strike dataframe with a `time` column.

    Returns:
        Dataframe with a new `hour` column (Int64, NaN when time is missing).
    """
    df = df.copy()
    df["hour"] = pd.to_numeric(df["time"].str.split(":").str[0]).astype("Int64")
    return df


def label_damage_levels(df, damage_labels=DAMAGE_LABELS):
    """Replace damage codes (N, M, S, D, M?) with readable labels, as an unordered categorical.

    Args:
        df: Strike dataframe.
        damage_labels: Mapping of FAA damage code to label; its order sets the category order.

    Returns:
        Dataframe with labelled categorical `damage_level`.
    """
    df = df.copy()
    labels = df["damage_level"].map(damage_labels)
    df["damage_level"] = pd.Categorical(labels, categories=list(damage_labels.values()))
    return df


def apply_ordered_categories(df, ordered_categories=ORDERED_CATEGORIES):
    """Turn ordinal text columns into ordered categoricals.

    Args:
        df: Strike dataframe.
        ordered_categories: Mapping of column name to its levels, lowest first.

    Returns:
        Dataframe with ordered categorical columns.
    """
    df = df.copy()
    for col, levels in ordered_categories.items():
        df[col] = pd.Categorical(df[col], categories=levels, ordered=True)
    return df


def add_species_known(df):
    """Flag reports where the animal was identified (not an "Unknown ..." category).

    Args:
        df: Strike dataframe with a `species` column.

    Returns:
        Dataframe with a boolean `species_known` column.
    """
    df = df.copy()
    df["species_known"] = ~df["species"].str.startswith("Unknown", na=True)
    return df


def remove_implausible_values(df, plausible_max=PLAUSIBLE_MAX):
    """Set values above physical limits to missing.

    Args:
        df: Strike dataframe.
        plausible_max: Mapping of column name to its largest plausible value.

    Returns:
        Dataframe with implausible values as NaN.
    """
    df = df.copy()
    for col, max_value in plausible_max.items():
        df[col] = df[col].mask(df[col] > max_value)
    return df


CLEANING_STEPS = [
    decimals_to_float,
    blanks_to_missing,
    drop_empty_and_constant_columns,
    unknown_codes_to_missing,
    drop_duplicate_strikes,
    codes_to_integers,
    add_hour,
    label_damage_levels,
    apply_ordered_categories,
    add_species_known,
    remove_implausible_values,
]


def describe_changes(df_before, df_after, step_name):
    """List the rows, columns and values a cleaning step removed or added.

    Args:
        df_before: Dataframe before the step.
        df_after: Dataframe after the step (index must be a subset of df_before's).
        step_name: Name of the step, used in the log.

    Returns:
        List of dicts, one per change, with step, column, change, count and rows_after.
    """
    changes = []

    n_rows_dropped = len(df_before) - len(df_after)
    if n_rows_dropped:
        changes.append({"column": "(all)", "change": "rows dropped", "count": n_rows_dropped})

    for col in [c for c in df_before.columns if c not in df_after.columns]:
        changes.append({"column": col, "change": "column dropped (non-missing values lost)",
                        "count": df_before[col].notna().sum()})

    for col in [c for c in df_after.columns if c not in df_before.columns]:
        changes.append({"column": col, "change": "column added (non-missing values)",
                        "count": df_after[col].notna().sum()})

    # Compare missingness on the rows that survived the step
    kept_before = df_before.loc[df_after.index]
    for col in [c for c in df_after.columns if c in df_before.columns]:
        n_new_missing = (df_after[col].isna() & kept_before[col].notna()).sum()
        if n_new_missing:
            changes.append({"column": col, "change": "values set to missing", "count": n_new_missing})

    if not changes:
        changes.append({"column": "", "change": "no change", "count": 0})

    return [{"step": step_name, **change, "rows_after": len(df_after)} for change in changes]


def clean_strikes(df_raw):
    """Run all cleaning steps and record what each one changed.

    Args:
        df_raw: Raw STRIKE_REPORTS dataframe, in its original row order.

    Returns:
        df_clean: Cleaned dataframe, with `raw_row_id` linking each row to df_raw.
        cleaning_log: Dataframe with one row per change (step, column, change, count, rows_after).
    """
    # Lowercase names (same as read_me.xls otherwise) and a key back to the raw row
    df = df_raw.copy()
    df.columns = df.columns.str.lower()
    df.insert(0, "raw_row_id", range(len(df)))

    log = [{"step": "load_raw", "column": "", "change": "rows loaded", "count": len(df), "rows_after": len(df)}]
    for step in CLEANING_STEPS:
        df_next = step(df)
        log += describe_changes(df, df_next, step.__name__)
        df = df_next

    return df.reset_index(drop=True), pd.DataFrame(log)


if __name__ == "__main__":
    df_raw = pd.read_parquet(PROJECT_DIR / "data" / "raw" / "strike_reports.parquet")
    df_clean, cleaning_log = clean_strikes(df_raw)

    clean_path = PROJECT_DIR / "data" / "processed" / "strikes_clean.parquet"
    log_path = PROJECT_DIR / "results" / "cleaning_log.csv"
    df_clean.to_parquet(clean_path, index=False)
    cleaning_log.to_csv(log_path, index=False)

    print(f"Saved {len(df_clean):,} rows x {df_clean.shape[1]} columns to {clean_path}")
    print(f"Saved cleaning log ({len(cleaning_log)} entries) to {log_path}")
