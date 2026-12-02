# Bird Strike Risk: When Wildlife Meets Aviation

**Client question:** *An airport authority wants to know where and when its wildlife risk is highest,
and where to spend its wildlife-control budget.*

This project uses the FAA Wildlife Strike Database, which holds about 361k reported collisions between aircraft
and wildlife in the US from 1990 to 2026. It ranks airports fairly by risk, finds what drives damage
and cost, tests two natural experiments, and forecasts monthly strikes so airports can plan
wildlife-control staffing.

> Status: data pipeline, EDA, the airport ranking (Q1) and the damage model (Q2) are done and confirmed on held-out data. Cost modelling (Q3) is next.

## Data

| Source | Purpose | Status |
|---|---|---|
| [FAA Wildlife Strike Database](https://wildlife.faa.gov) | Main table of strike events | ✅ downloaded |
| FAA ATADS airport operations | Traffic denominator: strikes per 10k operations | ✅ downloaded manually (see Setup) |
| [OurAirports](https://ourairports.com/data/) | Airport location → migratory flyway | ✅ downloaded |
| NOAA weather (optional) | Weather on strike days | to do |
| Species body-mass lookup (e.g. AVONET) | Explains damage severity | to do |

**Holdout:** the strike table (`STRIKE_REPORTS`, snapshot of 19 Nov 2026) has 361,264 reports × 103 columns from
1990 to November 2026. Incident years 2024–2026 are held out for final confirmation, so all exploration and model
building uses 1990–2023. The airport ranking used 2024–25 once, for its final check.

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

## Airport ranking and forecast

From [05_airport_ranking](notebooks/05_airport_ranking.ipynb) (516 towered airports with FAA traffic data, 2016–2025):

- **Model:** each airport's strike rate per operation, relative to the national rate, estimated with a *random-walk
  empirical-Bayes* model:
  - **Pooled:** small airports with few strikes are pulled toward the national rate instead of being ranked on noise.
  - **Allowed to drift:** an airport's rate can move from year to year, by about 23% a year at the fitted level.
  - **Overdispersed:** year-to-year noise is negative binomial rather than Poisson.
  - **Three parameters in total,** fitted by maximum likelihood.
  - **How it was chosen:** step by step from a naive baseline, with every step recorded in
    [results/analysis_log.md](results/analysis_log.md). Traffic mix, airport size and location added nothing once the
    airport's own history is used.
- **Forecast quality, one year ahead:**
  - **Holdout (2024–2025, used once):** CRPS 15.3% better than the naive last-year rate [10.5, 19.4].
    Calibration 1.03 (observed / forecast). The 95% intervals contain 94.2% of airport-years, 91–98% by airport size.
  - **Cross-validation (2019–2023):** 15.8% better than naive, 94.8% coverage.
- **Highest current strike rates (2023):** Southwest Florida (RSW), Tweed New Haven (HVN), Memphis (MEM), Sioux City (SUX),
  Kansas City (MCI) and Sacramento (SMF), at 13.7–16.0 reported strikes per 10,000 operations. That is about 5x the
  national rate (2.8) and 10x the median airport (1.3).
- **How to read the ranking:**
  - **The exact order is uncertain.** The 95% intervals of neighbouring airports overlap, and only 11–13 of the 2023
    top 25 were still in the observed top 25 a year later. The robust message is which airports sit far above the
    national rate.
  - **These are reported rates.** They mix wildlife risk with how actively an airport searches for and reports strikes;
    most of an airport's year-to-year movement is in carcass-found reports.
  - **Caveats on the evaluation:** forecasts use the actual traffic of the forecast year (in practice, planned traffic).
    The 2024–25 holdout had also been used by an earlier, discarded version of this analysis.

![Forecast vs observed strike rate](results/figures/05_rate_forecast_vs_observed.png)

## What drives damage when a strike happens

From [07_damage_model](notebooks/07_damage_model.ipynb) (98,061 airplane strike reports with a known damage level,
2016–2025; confirmed once on January–August 2026):

- **Model:** a logistic mixed model of the chance that a reported strike damaged the aircraft. Fixed effects are animal
  size, number of animals struck, flight phase, height, aircraft mass class, time of day, year and month, plus random
  effects for species and operator. It was built step by step from a logistic baseline; each step is in
  [results/analysis_log.md](results/analysis_log.md).
- **Quality:**
  - Cross-validation (by airport): AUC 0.854, log loss 28% below the base rate.
  - Unseen 2026: AUC 0.826, PR-AUC 0.37 against a base rate of 0.05, calibrated (observed / predicted 0.99).
- **What goes with damage, other factors equal** (confirmed on 2026 unless noted):
  - **Animal:** medium animals about 9x and large about 11x the odds of small ones. Species matter beyond size:
    deer, vultures and teal are far worse than their size class, ground mammals and small songbirds far safer.
  - **Several animals at once:** about 1.9x for 2–10 animals.
  - **Height:** about 2–2.6x above 1,000 ft and 7x above 10,000 ft, compared with strikes at 0–100 ft.
  - **Aircraft:** small aircraft (mass classes 1–2) about 1.6–2.5x airliners. Without adjusting for the operator
    this looked like 4x: private and business owners mainly report strikes that caused damage.
  - **Climb and season** (direction confirmed, not significant on eight months of 2026): climb about 1.9x ground;
    May–September about 25–30% lower odds than winter.
- **Caveats:** these are associations among reported, inspected strikes. Species identification and operator reporting
  are partly selected by damage, so species and operator effects mix risk with reporting practice.

## Analysis plan

1. **EDA and data quality:** seasonality, time of day, altitude profile and top species, with an open look at reporting bias.
2. **Fair airport ranking:** ✅ done, as a random-walk empirical-Bayes model of strikes per operation with a 1-year-ahead forecast (see above).
3. **What causes damage?** ✅ done, as a logistic mixed model with species and operator effects (see above).
4. **Cost modeling:** a severity model of log repair cost given a reported cost (what drives the cost of a damaging strike). Expected annual loss per airport was dropped: cost reporting depends strongly on operator type (38% of business and private damaging strikes are costed vs 18% for airlines).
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
