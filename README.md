# Bird Strike Risk: When Wildlife Meets Aviation

**Client question:** *An airport authority wants to know where and when its wildlife risk is highest,
and where to spend its wildlife-control budget.*

This project uses the FAA Wildlife Strike Database, which holds about 361k reported collisions between aircraft
and wildlife in the US from 1990 to 2026. It ranks airports fairly by risk, finds what drives damage
and cost, tests two natural experiments, and forecasts monthly strikes so airports can plan
wildlife-control staffing.

> Status: project setup done. The data pipeline works; the analysis is in progress.

## Data

| Source | Purpose | Status |
|---|---|---|
| [FAA Wildlife Strike Database](https://wildlife.faa.gov) | Main table of strike events | ✅ downloaded |
| FAA ATADS / OPSNET airport operations | Traffic denominator: strikes per 10k flights | to do |
| NOAA weather (optional) | Weather on strike days | to do |
| Species body-mass lookup (e.g. AVONET) | Explains damage severity | to do |

First look at the strike table (`STRIKE_REPORTS`, snapshot of 19 Nov 2026):
- 361,264 reports × 103 columns, 2,811 airports, 974 species.
- Reporting grows steadily: 11.6k strikes in 2020 (COVID), 24.5k in 2025. 2026 is a partial year.
- Messy in realistic ways: `HEIGHT` is missing in 51% of reports, `SPEED` in 69% and repair cost in 98.5%.
  Missing values are often blank strings (for example, `DAMAGE_LEVEL` is `''` in 35% of rows).
- Reporting is voluntary and has changed over time, so raw counts show reporting effort as well as risk.

The column definitions are in `data/raw/read_me.xls`, which ships with the download.

## Analysis plan

1. **EDA and data quality:** seasonality, time of day, altitude profile and top species, with an open look at reporting bias.
2. **Fair airport ranking:** a negative binomial GLM with log traffic as an offset, empirical-Bayes shrinkage and a funnel plot, so that small airports with few flights don't top the list.
3. **What causes damage?** A logistic regression of P(damage) on species mass, flight phase, altitude, engine count and aircraft type, reported as odds ratios with confidence intervals.
4. **Cost modeling:** repair costs are heavy-tailed, so a log-normal or Tweedie model, used to estimate expected annual loss per airport.
5. **Quasi-experiments:**
   - Interrupted time series: did reporting jump after the "Miracle on the Hudson" landing in January 2009?
   - COVID as a natural experiment: when traffic fell by about 60% in 2020, did the strike rate per flight change?
6. **Forecasting:** monthly strikes per major airport with SARIMA or ETS.

## Deliverables

- A consulting-style case study report with a one-page executive summary
- A Streamlit dashboard, *Airport Wildlife Risk Explorer*, showing a risk calendar, top species and a peer benchmark for each airport
- Tested data-cleaning functions

## Project structure

```
bird-strike-risk/
├── data/
│   ├── raw/            # FAA download + parquet export (not versioned)
│   └── processed/      # cleaned / derived data
├── notebooks/          # numbered analysis notebooks
├── src/                # reusable code (download, cleaning, models, plots)
├── results/            # figures and tables
├── tests/              # tests for the cleaning functions
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
python src/download_data.py   # downloads ~75 MB, writes data/raw/strike_reports.parquet
python src/cleaning.py        # writes data/processed/strikes_clean.parquet + results/cleaning_log.csv
pytest                        # tests for the cleaning steps
```

**Cleaning** ([src/cleaning.py](src/cleaning.py)) fixes how the data is stored: types, blank strings and "unknown" codes
become missing, duplicates and empty or redacted columns are removed, and physically impossible values are set to missing.
It does no imputation and doesn't filter rows by analysis needs. Every change is counted in `results/cleaning_log.csv`.
Each row keeps `raw_row_id`, its position in `strike_reports.parquet`, so filtered rows can always be traced back to the raw data.

Known limitation: in the yes/no columns (`str_*`, `dam_*`, `indicated_damage`), `False` means "no" *or* "not reported".
For example, every report with a blank damage level has `indicated_damage = False`. Damage analyses therefore use `damage_level`.

The FAA ships the data as an MS Access file. Reading it needs the *Microsoft Access Driver (\*.mdb, \*.accdb)*,
which comes with Windows or Office. Its bitness must match your Python.
Once `strike_reports.parquet` exists, the rest of the project only reads the parquet file.
