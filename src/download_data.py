"""Download the FAA Wildlife Strike Database and export the strike table to parquet.

The FAA publishes the database as a zipped MS Access file (Public.accdb).
Reading it needs the Microsoft Access ODBC driver, which ships with Windows/Office.
The parquet export is a lossless format change, so it stays in data/raw.

Usage:
    python src/download_data.py
"""
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd
import pyodbc

DATA_URL = "https://wildlife.faa.gov/assets/database.zip"
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def download_and_extract(url, raw_dir):
    """Download the FAA zip file and extract it.

    Args:
        url: URL of the FAA database zip.
        raw_dir: Folder for the zip and its contents.

    Returns:
        Path to the extracted Access database.
    """
    zip_path = raw_dir / "faa_wildlife_strikes.zip"
    urlretrieve(url, zip_path)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(raw_dir)
    return raw_dir / "Public.accdb"


def read_strike_table(db_path):
    """Read the STRIKE_REPORTS table from the Access database.

    Args:
        db_path: Path to Public.accdb.

    Returns:
        Dataframe with one row per reported strike.
    """
    conn_str = r"DRIVER={Microsoft Access Driver (*.mdb, *.accdb)};DBQ=" + str(db_path)
    with pyodbc.connect(conn_str) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM STRIKE_REPORTS")
        columns = [col[0] for col in cursor.description]
        rows = cursor.fetchall()
    return pd.DataFrame.from_records(rows, columns=columns)


if __name__ == "__main__":
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {DATA_URL} ...")
    db_path = download_and_extract(DATA_URL, RAW_DIR)

    print("Reading STRIKE_REPORTS ...")
    df_strikes = read_strike_table(db_path)

    output_path = RAW_DIR / "strike_reports.parquet"
    df_strikes.to_parquet(output_path, index=False)
    print(f"Saved {len(df_strikes):,} rows x {df_strikes.shape[1]} columns to {output_path}")
