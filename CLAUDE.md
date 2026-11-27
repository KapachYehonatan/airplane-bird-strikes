# Bird Strike Risk

## Goal
- **Question:** an airport authority wants to know where and when its wildlife risk is highest, and where to
  spend its wildlife-control budget.
- **Type:** several questions (see README "Analysis plan"): airport ranking and forecasting (Q1, restarted
  2026-11-27), inference on damage drivers (Q2), cost modelling, quasi-experiments, monthly forecasting.
- **Deliverable:** consulting-style case study with a one-page executive summary; Streamlit dashboard
  (*Airport Wildlife Risk Explorer*); tested data-cleaning functions.
- **Success criterion (Q1):** to be set in the Q1 protocol.

## Data
- **Sources:** `data/raw/strike_reports.parquet` (FAA Wildlife Strike Database, snapshot 19 Nov 2026),
  `data/raw/atads_airport_operations.xls` (FAA ATADS traffic, 2016–2025), `data/raw/ourairports/airports.csv`
  (airport locations). Cleaned: `data/processed/strikes_clean.parquet`, `data/processed/atads_airport_year.parquet`.
- **Reporting is voluntary** and changed over time: raw counts mix reporting effort with risk; damage-severity
  coding changed around 2016 (use *any damage*). Use `damage_level`, not the `dam_*` / `indicated_damage` flags
  (`False` there also means "not reported").
- **Q2 unit (planned):** strike event; dependence by airport and species.

## Validation protocol

### Holdout (project-wide)
- **Rule:** incident years 2024–2026 (strikes and traffic), fixed by the user on 2026-11-27. Excluded from all EDA
  and model fitting with `src/filters.py::drop_holdout`; each question uses it once, for its final confirmation.
- **2026 is partial:** Jan–Aug look complete in the snapshot; September onward is still being reported.
  No ATADS traffic for 2026 has been downloaded yet.
- **Caveat, not fully unseen:** the first Q1 attempt (archived in git commit `67a6863`) analysed 2016–2025 and
  used 2024–25 as its holdout, so 2024–25 airport strike counts and that model's results on them are known
  (95% coverage 0.84, national level under-forecast by 7%). The EDA notebooks also covered 2024–25 before they
  were rerun without the holdout. Only 2026 has never been analysed. Report this with any result on the holdout.

### Q1 Airport ranking and forecast (restarted 2026-11-27)
Not defined yet. Define the unit, target, CV, metric, comparison test, δ and stopping rule with
`/start-data-project` before any Q1 EDA or model.

### Q2 What causes damage? (not yet defined)
Define the CV, metric, comparison test and δ with `/start-data-project` before any EDA on damage drivers.

## Current state

### Q1
- **Baseline / current best:** none yet (restarted; see log 2026-11-27).
- **Next step:** `/start-data-project` for Q1.

## Conventions
- **Environment:** project `.venv`; Jupyter kernel `bird-strike-risk`. Install anything into `.venv` only,
  never into the global Python.
- **Run order:** `src/download_data.py` → `src/cleaning.py` → `src/load_traffic.py`; then the notebooks.
  `python -m pytest` must pass.
- **Helpers:** `src/filters.py::drop_holdout` right after loading data, and `filter_rows` for every other row
  filter; `src/plots.py::set_plot_style, save_figure, label_line_ends`.
- **Pitfalls:**
  - On Windows, scripts that use multiprocessing (e.g. PyMC sampling) need an `if __name__ == "__main__":` guard.
  - Store operations as int64; compute rates before multiplying by totals.
  - Rows keep `raw_row_id` for tracing back to the raw data.
