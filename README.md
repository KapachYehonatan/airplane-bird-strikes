# Bird Strike Risk: When Wildlife Meets Aviation

**Client question:** *An airport authority wants to know where and when its wildlife risk is highest,
and where to spend its wildlife-control budget.*

This project uses the FAA Wildlife Strike Database, which holds about 361k reported collisions between aircraft
and wildlife in the US from 1990 to 2026. It ranks airports fairly by risk, finds what drives damage
and cost, tests two natural experiments, and forecasts monthly strikes so airports can plan
wildlife-control staffing.

> Status: data pipeline, EDA and the airport ranking model are done. The damage and cost models, quasi-experiments and dashboard are next.

## Data

| Source | Purpose | Status |
|---|---|---|
| [FAA Wildlife Strike Database](https://wildlife.faa.gov) | Main table of strike events | ✅ downloaded |
| FAA ATADS airport operations | Traffic denominator: strikes per 10k operations | ✅ downloaded manually (see Setup) |
| [OurAirports](https://ourairports.com/data/) | Airport location → migratory flyway | ✅ downloaded |
| NOAA weather (optional) | Weather on strike days | to do |
| Species body-mass lookup (e.g. AVONET) | Explains damage severity | to do |

First look at the strike table (`STRIKE_REPORTS`, snapshot of 19 Nov 2026):
- 361,264 reports × 103 columns, 2,811 airports, 974 species.
- Reporting grows steadily: 11.6k strikes in 2020 (COVID), 24.5k in 2025. 2026 is a partial year.
- Messy in realistic ways: `HEIGHT` is missing in 51% of reports, `SPEED` in 69% and repair cost in 98.5%.
  Missing values are often blank strings (for example, `DAMAGE_LEVEL` is `''` in 35% of rows).
- Reporting is voluntary and has changed over time, so raw counts show reporting effort as well as risk.

The column definitions are in `data/raw/read_me.xls`, which ships with the download.

## EDA findings so far

From [02_eda_reporting_bias](notebooks/02_eda_reporting_bias.ipynb) (1990–2025) and [03_eda_risk_patterns](notebooks/03_eda_risk_patterns.ipynb) (2016–2025):

- **Reporting, not risk, drives the long-term growth.** All reports grew about 9.7x since the early 1990s, but reports with damage grew only about 2.3x. Reporting has moved from pilots to airport staff and carcass finds.
- **Damage severity coding changed around 2016.** Since 2017, about 80% of damaging reports have *undetermined* severity, so the models use *any damage* (yes/no).
- **When:** strikes peak from July to October, but *damaging* strikes peak during the spring and autumn migrations (April and October).
- **Where in the flight:** about a third of strikes happen on the runway (take-off or landing roll), and 58% of airborne strikes are at or below 1,000 ft. Airborne strikes are about twice as likely to cause damage as ground strikes.
- **What:** small birds are struck most often, while vultures, Canada geese, raptors and deer cause most of the damage. The damage share is 2.9% for small animals, 19% for medium and 43% for large.
- **Cost:** repair cost is known for under 1% of strikes, and the top 1% of costed strikes account for 48% of all repair cost.

## Airport ranking

From [04_airport_ranking](notebooks/04_airport_ranking.ipynb) (492 contiguous-US towered airports, 2016–2025):

- **Model:** the *strike-rate mixed model*, a negative binomial mixed model of strikes per operation with three covariates.
  - **Between airports:** local-traffic share and migratory flyway.
  - **Over time:** the yearly change in an airport's air-carrier share.
  - **National level:** a random walk with no trend.
  - **How it was chosen:** covariates by cross-validated selection; the model structure by a sequential search with rolling-origin CV. The full record is in [results/analysis_log.md](results/analysis_log.md).
- **Quality, 1 year ahead** (rolling-origin CV: fit 2016..T, forecast T+1, for test years 2020–2023):
  - R² (deviance) 0.871, airport rank correlation 0.889, calibration 0.998.
  - 95% intervals contain the outcome for 93.6% of airport-years, evenly across airport sizes.
- **Benchmarks:**
  - It beats a naive last-year-rate forecast on every metric. The interval score is 15% lower, which is borderline significant after Holm correction (p = 0.052).
  - It ties a LightGBM model (no significant difference) while staying interpretable.
- **Highest strike rate per flight:** Southwest Florida (RSW), Kansas City (MCI), Sacramento (SMF), Memphis (MEM) and Cincinnati (CVG), at 13.6–15.7 strikes per 10,000 operations. The median airport has 1.5.
- **Peer benchmark:** 178 airports have a credibly higher rate than similar airports. The largest ratios are Tweed-New Haven (11×), Quad City (7.4×) and Phoenix-Mesa (7×).

## Analysis plan

1. **EDA and data quality:** seasonality, time of day, altitude profile and top species, with an open look at reporting bias.
2. **Fair airport ranking:** ✅ done, as a negative binomial mixed model with partial pooling (see above).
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
├── tests/              # tests for cleaning, traffic loading, the airport-year table and model helpers
├── requirements.txt
└── README.md
```

## Setup

The project runs in its own virtual environment, because PyMC needs newer numpy than many global setups:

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

Run the notebooks with the `bird-strike-risk` kernel. Notebook 04 fits the PyMC model five times (four cross-validation folds and the final fit), which takes about 15 minutes.

**Cleaning** ([src/cleaning.py](src/cleaning.py)) fixes how the data is stored: types, blank strings and "unknown" codes
become missing, duplicates and empty or redacted columns are removed, and physically impossible values are set to missing.
It does no imputation and doesn't filter rows by analysis needs. Every change is counted in `results/cleaning_log.csv`.
Each row keeps `raw_row_id`, its position in `strike_reports.parquet`, so filtered rows can always be traced back to the raw data.

Known limitation: in the yes/no columns (`str_*`, `dam_*`, `indicated_damage`), `False` means "no" *or* "not reported".
For example, every report with a blank damage level has `indicated_damage = False`. Damage analyses therefore use `damage_level`.

The FAA ships the data as an MS Access file. Reading it needs the *Microsoft Access Driver (\*.mdb, \*.accdb)*,
which comes with Windows or Office. Its bitness must match your Python.
Once `strike_reports.parquet` exists, the rest of the project only reads the parquet file.
