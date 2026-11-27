# Bird Strike Risk

## Goal
- **Question:** an airport authority wants to know where and when its wildlife risk is highest, and where to
  spend its wildlife-control budget.
- **Type:** several questions (see README "Analysis plan"): ranking/forecasting (Q1, done), inference on damage
  drivers (Q2, next), cost modelling, quasi-experiments, monthly forecasting.
- **Deliverable:** consulting-style case study with a one-page executive summary; Streamlit dashboard
  (*Airport Wildlife Risk Explorer*); tested data-cleaning functions.
- **Success criterion (Q1):** a fair airport ranking and 1-year-ahead forecast that beats the naive
  last-year-rate forecast, with calibrated 95% intervals.

## Data
- **Sources:** `data/raw/strike_reports.parquet` (FAA Wildlife Strike Database), `data/raw/atads_airport_operations.xls`
  (FAA ATADS traffic), `data/raw/ourairports/airports.csv` (location → flyway). Cleaned: `data/processed/strikes_clean.parquet`.
- **Reporting is voluntary** and changed over time: raw counts mix reporting effort with risk; damage-severity
  coding changed around 2016 (use *any damage*). Use `damage_level`, not the `dam_*` / `indicated_damage` flags
  (`False` there also means "not reported").
- **Q1 unit:** airport-year, 492 contiguous-US towered airports, 2016–2025; outcome = reported strikes, exposure = operations.
- **Q1 dependence:** years nested in airports (resample airports); one national path per year, so coverage CIs
  that treat airports as independent understate uncertainty.
- **Q2 unit (planned):** strike event; dependence by airport and species.

## Validation protocol

### Q1 Airport ranking and forecast (done)
- **Holdout:** 2024–25. **Used** on 2026-11-22 (Step 4 final confirmation of model C) and 2026-11-23 (all-models
  comparison), so it is no longer clean for any model.
- **Reported evaluation:** 1-year-ahead rolling-origin CV, fit 2016..T and forecast T+1 for T = 2019–2022
  (matches the client's use).
- **Primary metric:** 95% interval score per airport-year (lower is better). Secondary: Poisson deviance,
  R² (deviance) vs the national-rate model, calibration (obs/forecast), 95% coverage overall and by size quartile, Spearman.
- **Comparing models:** paired bootstrap over airports of the per-airport score difference (B = 10,000, seed 42,
  two-sided); Holm across the candidates in a round.
- **δ:** not set; the search stopped on significance alone.
- **Stopping rule:** a round with no Holm-significant improvement ends the search (applied in Step 4 and Step 5).

### Q2 What causes damage? (not yet defined)
Define the holdout, CV, metric, comparison test and δ with `/start-data-project` (protocol step) before any EDA
on damage drivers.

## Current state

### Q1 (closed 2026-11-23)
- **Baseline:** naive last-year rate × next-year operations: interval score 54.662, coverage 0.940
  (log: 2026-11-23 Step 5).
- **Current best:** strike-rate mixed model (log name "model C"): NB GLMM, airport effects on local share +
  flyway, yearly air-carrier-share change, random-walk national level. Interval score 47.450, R² 0.871,
  calibration 0.998, coverage 0.936, Spearman 0.889. Vs naive: +7.212 [+0.846, +14.466] per airport-year,
  Holm p = 0.052 (borderline). Ties LightGBM (p = 0.358). (log: 2026-11-23 Model C finalized)
- **Known weaknesses:**
  - One dispersion ψ for all airports, so intervals at the very largest airports are wide (Denver 2023: 375–1,269 around 732).
  - Multi-year forecasts: 2-year 2024–25 coverage 0.84, and the national level was under-forecast by 7% (the random walk has no drift).
  - Reporting effort can't be separated from risk.
- **Next question in the plan:** Q2, damage drivers (logistic regression of P(damage), odds ratios with CIs).

## Conventions
- **Environment:** project `.venv` (PyMC needs newer numpy); Jupyter kernel `bird-strike-risk`. Install anything
  into `.venv` only, never into the global Python.
- **Run order:** `src/download_data.py` → `src/cleaning.py` → `src/load_traffic.py`; then the notebooks.
  `python -m pytest` must pass.
- **Helpers:** `src/filters.py::filter_rows` for every row filter; `src/plots.py::set_plot_style, save_figure,
  label_line_ends`; `src/rate_model.py::paired_bootstrap, holm_adjust` for model comparisons.
- **Pitfalls:**
  - Scripts that fit PyMC models need an `if __name__ == "__main__":` guard (Windows multiprocessing).
  - Store operations as int64; compute rates before multiplying by totals.
  - Rows keep `raw_row_id` for tracing back to the raw data.
