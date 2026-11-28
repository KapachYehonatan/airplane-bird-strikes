# Bird Strike Risk: When Wildlife Meets Aviation

**Client question:** *An airport authority wants to know where and when its wildlife risk is highest,
and where to spend its wildlife-control budget.*

This project uses the FAA Wildlife Strike Database, which holds about 361k reported collisions between aircraft
and wildlife in the US from 1990 to 2026. It ranks airports fairly by risk, finds what drives damage
and cost, tests two natural experiments, and forecasts monthly strikes so airports can plan
wildlife-control staffing.

> Status: data pipeline, EDA and the airport ranking model are done (cross-validated); its one-time holdout check is next, then the damage model.

## Data

| Source | Purpose | Status |
|---|---|---|
| [FAA Wildlife Strike Database](https://wildlife.faa.gov) | Main table of strike events | ✅ downloaded |
| FAA ATADS airport operations | Traffic denominator: strikes per 10k operations | ✅ downloaded manually (see Setup) |
| [OurAirports](https://ourairports.com/data/) | Airport location → migratory flyway | ✅ downloaded |
| NOAA weather (optional) | Weather on strike days | to do |
| Species body-mass lookup (e.g. AVONET) | Explains damage severity | to do |

**Holdout:** the strike table (`STRIKE_REPORTS`, snapshot of 19 Nov 2026) has 361,264 reports × 103 columns from
1990 to November 2026. Incident years 2024–2026 are held out for final confirmation, so all analysis below uses 1990–2023.

First look at 1990–2023:
- 296,745 reports, 2,647 airports, 906 species.
- Reporting grows steadily: from 2.1k reports in 1990 to 19.6k in 2023, with a dip to 11.6k in 2020 (COVID).
- Messy in realistic ways: `HEIGHT` is missing in 49% of reports, `SPEED` in 68% and repair cost in 98.3%.
  Missing values are often blank strings (for example, `DAMAGE_LEVEL` is `''` in 35% of rows).
- Reporting is voluntary and has changed over time, so raw counts show reporting effort as well as risk.

The column definitions are in `data/raw/read_me.xls`, which ships with the download.

## EDA findings so far

From [02_eda_reporting_bias](notebooks/02_eda_reporting_bias.ipynb) (1990–2023) and [03_eda_risk_patterns](notebooks/03_eda_risk_patterns.ipynb) (2016–2023):

- **Reporting, not risk, drives the long-term growth.** All reports grew about 7.8x since the early 1990s, but reports with damage grew only about 1.8x. Reporting has moved from pilots to airport staff and carcass finds.
- **Damage severity coding changed around 2016.** Since 2017, 74–85% of damaging reports have *undetermined* severity, so the models use *any damage* (yes/no).
- **When:** strikes peak from July to October, but *damaging* strikes peak during the spring and autumn migrations (April and October).
- **Where in the flight:** about a third of strikes happen on the runway (take-off or landing roll), and 59% of airborne strikes are at or below 1,000 ft. Airborne strikes are about twice as likely to cause damage as ground strikes.
- **What:** small birds are struck most often, while vultures, Canada geese, raptors and deer cause most of the damage. The damage share is 3.0% for small animals, 19% for medium and 44% for large.
- **Cost:** repair cost is known for under 1% of strikes, and the top 1% of costed strikes account for 49% of all repair cost.

## Analysis plan

1. **EDA and data quality:** seasonality, time of day, altitude profile and top species, with an open look at reporting bias.
2. **Fair airport ranking:** strikes per operation, ranked so that small airports with few flights don't top the list, plus a 1-year-ahead forecast. The model is built up step by step from a baseline.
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
│   ├── raw/            # FAA strike download, ATADS export, OurAirports list (not versioned)
│   └── processed/      # cleaned / derived data
├── notebooks/          # numbered analysis notebooks
├── src/                # reusable code (download, cleaning, models, plots)
├── results/            # figures and tables
├── tests/              # tests for cleaning, row filters and traffic loading
├── requirements.txt
└── README.md
```

## Setup

The project runs in its own virtual environment:

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt          # (macOS/Linux: .venv/bin/python)
.venv/Scripts/python -m ipykernel install --sys-prefix --name bird-strike-risk

.venv/Scripts/python src/download_data.py   # downloads ~75 MB, writes data/raw/strike_reports.parquet
.venv/Scripts/python src/cleaning.py        # writes data/processed/strikes_clean.parquet + results/cleaning_log.csv
.venv/Scripts/python src/load_traffic.py    # writes data/processed/atads_airport_year.parquet
.venv/Scripts/python -m pytest
```

Two inputs are downloaded by hand:
- **ATADS traffic:** from https://aspm.faa.gov/opsnet/sys/Airport.asp, choose Standard Report, calendar Years 2016–2025, group by Airport + Date, no airport selected (= all), No Filters, MS Excel output. Save it as `data/raw/atads_airport_operations.xls`.
- **OurAirports list:** https://davidmegginson.github.io/ourairports-data/airports.csv, saved as `data/raw/ourairports/airports.csv`.

Run the notebooks with the `bird-strike-risk` kernel.

**Cleaning** ([src/cleaning.py](src/cleaning.py)) fixes how the data is stored: types, blank strings and "unknown" codes
become missing, duplicates and empty or redacted columns are removed, and physically impossible values are set to missing.
It does no imputation and doesn't filter rows by analysis needs. Every change is counted in `results/cleaning_log.csv`.
Each row keeps `raw_row_id`, its position in `strike_reports.parquet`, so filtered rows can always be traced back to the raw data.

Known limitation: in the yes/no columns (`str_*`, `dam_*`, `indicated_damage`), `False` means "no" *or* "not reported".
For example, every report with a blank damage level has `indicated_damage = False`. Damage analyses therefore use `damage_level`.

The FAA ships the data as an MS Access file. Reading it needs the *Microsoft Access Driver (\*.mdb, \*.accdb)*,
which comes with Windows or Office. Its bitness must match your Python.
Once `strike_reports.parquet` exists, the rest of the project only reads the parquet file.
