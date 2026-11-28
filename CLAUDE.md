# Bird Strike Risk

## Goal
- **Question:** an airport authority wants to know where and when its wildlife risk is highest, and where to
  spend its wildlife-control budget.
- **Type:** several questions (see README "Analysis plan"): airport ranking and forecasting (Q1, closed
  2026-11-28), inference on damage drivers (Q2, next), cost modelling, quasi-experiments, monthly forecasting.
- **Deliverable:** consulting-style case study with a one-page executive summary; Streamlit dashboard
  (*Airport Wildlife Risk Explorer*); tested data-cleaning functions.
- **Goal for Q1:** see the Q1 protocol (judged from the evidence, no fixed thresholds).

## Data
- **Sources:** `data/raw/strike_reports.parquet` (FAA Wildlife Strike Database, snapshot 19 Nov 2026),
  `data/raw/atads_airport_operations.xls` (FAA ATADS traffic, 2016–2025), `data/raw/ourairports/airports.csv`
  (airport locations). Cleaned: `data/processed/strikes_clean.parquet`, `data/processed/atads_airport_year.parquet`.
- **Reporting is voluntary** and changed over time: raw counts mix reporting effort with risk; damage-severity
  coding changed around 2016 (use *any damage*). Use `damage_level`, not the `dam_*` / `indicated_damage` flags
  (`False` there also means "not reported").
- **Q1 unit:** airport-year. Airports: the 516 towered airports in ATADS with operations > 0 in every year
  2016–2023 (494 contiguous US, 8 Alaska, 7 Hawaii, 7 territories); 4,128 airport-years in 2016–2023.
- **Q1 outcome:** reported strikes at the airport in the year (every strike whose `airport_id` links to it, any
  damage, any reporter); **exposure:** ATADS total operations. Reporting effort differs between airports and can't
  be separated from risk, so Q1 ranks *reported* strike rates.
- **Q1 keys:** strike `airport_id` (ICAO) → OurAirports `icao_code` / `gps_code` → `local_code` = ATADS `locid`.
  515 of 516 airports match; Palm Beach is `DJT` in OurAirports and `KDJT` in the strikes, so map it to `PBI`.
  About 81% of 2016–2023 strike rows link to a sample airport (14% have no airport ID; the rest are non-towered or
  foreign airports). ASG and TOP have no linked strike in 2016–2023; they stay in (zero is a valid outcome).
- **Q1 dependence:** years are nested in airports (repeated measures), so resample airports. All airports share each
  year's national conditions (e.g. 2020), so use several test years; coverage CIs that treat the airports of one
  year as independent understate uncertainty.
- **Q1 available at prediction time** (forecast for year T+1): strikes, operations and traffic mix up to year T;
  static airport attributes (location, region, elevation); operations in T+1 **as exposure only**. Not available:
  any other T+1 value (traffic mix, strikes) or any statistic computed over all years.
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
- **Used:** 2024–2025 by Q1 on 2026-11-28 (Step 4, final confirmation of the random-walk model). For Q2, 2024–25 is
  usable only if its data and target are disjoint from Q1's (Q1 used strike counts per airport-year); decide in Q2's
  protocol.

### Q1 Airport ranking and forecast (approved 2026-11-27, closed 2026-11-28)
- **Type:** prediction. The estimand is each airport's strike rate per operation in the next year; the 1-year-ahead
  count forecast (rate × operations) is how the rate is validated and what planning uses.
  Why: a ranking for budget allocation is only useful if it predicts next year's strikes.
- **Holdout:** 2024–2025 of the project holdout; 2026 is not used for Q1 (user's decision). Final confirmation,
  run once with the frozen model: rolling 1-year-ahead forecasts of 2024 (fit 2016–2023) and 2025
  (fit 2016–2024), scored and compared with the naive forecast like the CV. Airport-years without operations are
  not scored (logged). Report the "not fully unseen" caveat with the result.
  Why: the same refit-every-year use as in CV.
- **Model selection (CV):** rolling origin: fit 2016..T, forecast T+1, for T = 2018–2022 (test years 2019–2023;
  5 folds × 516 airports = 2,580 scored airport-years). Every data-dependent step (covariate scaling, airport
  averages, feature selection, tuning) is fit on the fold's training years only.
  Why: matches the annual-refit use and never trains on the future; the first origin keeps 3 training years.
- **Primary metric:** mean CRPS per airport-year of the 1-year-ahead predictive distribution (in strikes, lower is
  better). A comparator without its own distribution gets a Poisson distribution around its forecast.
  Why: one proper score for the whole forecast, so it rewards an accurate expected count *and* honest uncertainty
  without switching metrics later; it equals absolute error for a point forecast and stays finite when a model
  forecasts 0.
- **Secondary (descriptive):** Poisson deviance and R² (deviance) against the no-skill model; 95% interval coverage
  overall and by traffic-size quartile; calibration Σ observed / Σ forecast; Spearman correlation of forecast and
  observed rate (ranking).
- **Reference points** (built in the `baseline` step): no-skill = national rate in year T × operations;
  naive = the airport's own rate in year T × operations (what an analyst does without a model).
- **Comparing models:** paired bootstrap over airports of the per-airport CRPS difference, summed over the 5 test
  years (B = 10,000, seed 42); 95% percentile CI; two-sided p.
  Why: airports are the independent units and resampling them keeps the within-airport dependence. National year
  shocks are not resampled, so the CIs are somewhat too narrow.
- **Multiple testing:** Holm across the candidates in a round when a round has several (FWER 0.05).
  Why: Holm is valid under any dependence between candidates scored on the same data.
- **Decisions:** no fixed acceptance, rejection or stopping rules (δ and the stopping rule were removed by the user
  on 2026-11-27, after Steps 2–3; see log). Each adopt / keep / stop decision is argued from the evidence: effect
  size and CI on CRPS, the secondary metrics, whether the diagnosed failure is fixed, and the added complexity.
  Each candidate must still be motivated by a logged finding; the holdout is used once at the end.
- **Goal for Q1 (judged, not thresholded):** forecasts clearly better than the naive forecast on CRPS, with 95%
  intervals whose coverage is close to 0.95 overall and across airport sizes; then confirmed once on the holdout.

### Q2 What causes damage? (not yet defined)
Define the CV, metric and comparison test with `/start-data-project` before any EDA on damage drivers.

## Current state

### Q1 (closed 2026-11-28)
- **Reported performance (holdout 2024–2025, Step 4):** random walk vs naive CRPS −15.3% [−19.4, −10.5]; calibration
  1.025; 95% coverage 0.942 (0.91–0.98 by size quartile); vs EB −15.8% [−23.8, −7.2]. Top-25 overlap year to year 11–13
  of 25. Results in notebook 05 section 5 and the README.
- **Protocol:** approved 2026-11-27.
- **EDA:** done 2026-11-27 (log entry "EDA (exploratory): Q1 airport-years", notebook 04).
- **Baseline:** naive (airport's own rate in year T × operations in T+1): CRPS 5.645 [4.967, 6.395], coverage 0.710.
  No-skill (national rate): CRPS 19.056. (log: 2026-11-27 Step 1)
- **Current best:** random-walk EB (Step 3, adopted 2026-11-27). $\theta_{i,2016} \sim \mathrm{Gamma}(k, k)$,
  $\log\theta_{it} = \log\theta_{i,t-1} + \eta_{it}$ with $\eta_{it} \sim N(0, \sigma^2)$,
  $y_{it} \mid \theta_{it} \sim \mathrm{NB}(\theta_{it} r_t n_{it}, \psi)$, national level held at $r_T$; fitted by forward filter.
  CRPS 4.752 [4.205, 5.362] (vs EB −2.96% [−6.54, +0.48]); deviance 3.555; calibration 0.994; 95% coverage 0.948
  [0.939, 0.957], 0.936–0.957 by size quartile; σ̂ ≈ 0.24 (airport rates move ~24% a year, mostly reporting effort).
  It ranks airports by their *current* reported rate. (log: 2026-11-27 Step 3)
- **Previous best:** EB (constant airport effect): CRPS 4.897, −13.2% [−17.5, −8.6] vs naive; calibration 1.054;
  coverage 0.933. (log: 2026-11-27 Step 1)
- **Known weaknesses** (log: 2026-11-27 Diagnostics, random-walk EB):
  1. National year shocks (1.1% of out-of-fold deviance): ±4–6% a year, zero mean; the intervals ignore
     national-level uncertainty.
  2. Variance shape: intervals too narrow below ~25 strikes a year (variance ratio 1.3–1.8), too wide for the largest
     airports (0.53); coverage still 0.948 overall.
  3. Slightly too extreme forecasts: calibration slope 0.975; smallest forecasts under-forecast (1.48), 1.2% of CRPS.
  4. Island airports: coverage 0.83–0.91.
  - Headroom: LightGBM is worse than the random walk; covariates, traffic change and recency add ≤ 0.14% each.
- **Code:** consolidated 2026-11-28 in `src/rate_model.py` and `src/scoring.py` (tests pass); notebook 05 reproduces the
  logged CV numbers and gives the ranking (`results/tables/05_airport_ranking.csv`). Random walk vs naive: −15.8%
  [−17.7, −13.7]. Step scripts as run are archived in `results/step_runs/`.
- **Tried, not adopted:** Step 2, discounted EB (older years weighted λ^(T−t)): CRPS −1.20% [−3.10, +0.64],
  p = 0.197. Better point forecasts (deviance −8.3%) but intervals too wide (coverage 0.967), because a shared ψ
  absorbs the drift. The airport-level change is mostly in carcass-found reports (reporting effort).
- **Next question in the plan:** Q2, damage drivers. Start with `/start-data-project` for its protocol.

## Conventions
- **Environment:** project `.venv`; Jupyter kernel `bird-strike-risk`. Install anything into `.venv` only,
  never into the global Python.
- **Run order:** `src/download_data.py` → `src/cleaning.py` → `src/load_traffic.py`; then the notebooks.
  `python -m pytest` must pass.
- **Helpers:** `src/filters.py::drop_holdout` right after loading data, and `filter_rows` for every other row
  filter; `src/plots.py::set_plot_style, save_figure, label_line_ends`; `src/airport_year.py::build_airport_year`;
  `src/rate_model.py::forecast_scores, airport_rates`; `src/scoring.py::score_pmf, paired_bootstrap, holm_adjust`.
- **Pitfalls:**
  - On Windows, scripts that use multiprocessing (e.g. PyMC sampling) need an `if __name__ == "__main__":` guard.
  - Store operations as int64; compute rates before multiplying by totals.
  - Rows keep `raw_row_id` for tracing back to the raw data.
  - To run notebooks headless, set `JUPYTER_PATH=.venv/share/jupyter`: nbconvert resolves from the user
    site-packages and otherwise can't find the `bird-strike-risk` kernel.
