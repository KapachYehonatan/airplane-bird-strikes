# Bird Strike Risk

## Goal
- **Question:** an airport authority wants to know where and when its wildlife risk is highest, and where to
  spend its wildlife-control budget.
- **Type:** three questions (README "Analysis plan"): airport ranking and forecasting (Q1, closed 2026-11-28), damage
  drivers (Q2, closed 2026-11-28), repair cost by strike profile (Q3, closed 2026-12-02). The project ends with Q3 (user, 2026-12-02);
  the README's quasi-experiments and monthly forecasting are dropped.
- **Deliverable:** one-page executive summary (`results/executive_summary.md`, rendered to `.html`) and tested
  data-cleaning functions; the Streamlit dashboard was dropped by the user (2026-12-02).
- **Status:** project closed 2026-12-02. Final cleanup the same day removed unused code and outputs; step and
  diagnostics scripts as run (`results/step_runs/`) are in git history at commit `e6ab25e`.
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
- **Q2 unit:** strike report on an airplane (`ac_class` A) with a known damage level. Carcass-found reports never have
  one (0 of 41,319 in 2016–2023), so Q2 covers strikes where the aircraft was identified and inspected. 2016–2023:
  69,287 reports; with 2024–25 (29,759 reports with known damage, all aircraft) the training set is about 99k. Key
  `index_nr`, no duplicates. Q2 code drops 2026 on loading (not `drop_holdout`, which would also drop 2024–25).
- **Q2 outcome:** any damage (`damage_level` minor, substantial, destroyed or undetermined) vs none.
- **Q2 dependence:** reports cluster by airport (1,703, median 3 reports; 23% have no airport, mostly en route),
  species (701) and operator (359).
- **Q3 unit:** airplane strike report with a reported repair cost (> 0; FAA inflation-adjusted to 2026
  dollars). 1990–2025: 5,396 costed reports (1.6% of all, 24.6% of damaging; 110–240 a year), no zero costs; 2026: 65.
- **Q3 cost reporting is selected:** business and private owners report a cost for 37.9% of their damaging strikes,
  other operators (airlines) for 17.5%; business/private supply 51–61% of costed reports in every decade while having
  35% of damaging strikes. Costed reports: minor 2,102, substantial 1,668, undetermined 1,560, destroyed 37.
- **Q2 covariate completeness** (training, damage known): size missing 20%, phase 20%, height 37%, time of day 25%,
  speed 61% (not used), species unidentified 47%; aircraft mass and engines < 1%.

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
- **Used:** 2024–2025 by Q1 on 2026-11-28 (Step 4, final confirmation of the random-walk model). Q2 used 2024–25 as
  training data and Jan–Aug 2026 for its one-time confirmation (2026-11-28); 2026 is now used too. Q3 used its
  holdout (costed reports Jan 2024 – Aug 2026) once on 2026-12-02 (notebook 09 section 6). No clean holdout remains.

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

### Q2 What drives damage when a strike happens? (approved 2026-11-28, closed 2026-11-28)
- **Type:** explanation with prediction. Which strike characteristics are associated with any damage, and how
  strongly (odds ratios or average risk differences), conditional on a reported, inspected airplane strike.
  Association, not causal effect. Why: the client needs to know which situations and animals make a strike costly.
- **Data split:** EDA and model building on **2016–2025** (2024–25 included at the user's request); **confirmation
  set: Jan–Aug 2026** (10,348 reports with known damage, before the airplane filter), used once at the end.
  Why: uses all available data for building while keeping 2026, the only never-analysed data, for a selection-free
  check. September 2026 onward is incomplete in the snapshot.
- **Model building (user's choice, 2026-11-28): start simple, scale with evidence.** Baseline: logistic regression of
  any damage on the candidate factors below. Then, each step motivated by diagnostics: splines or interactions where
  residuals show structure; a GBM as the flexible benchmark, adopted as the model only if it clearly beats the best
  logistic model. Candidate factors:
  - animal size (small / medium / large / unknown);
  - flight phase (ground roll and taxi / take-off climb and departure / approach, descent and arrival /
    en route and local / unknown);
  - height for airborne strikes (bands or a spline; unknown as its own level);
  - aircraft mass class (1–5), number of engines, number of animals struck (1 / 2–10 / 11+);
  - time of day (day / dawn / dusk / night / unknown);
  - year, as a control for reporting era (EDA 02).
  Missing categories keep all reports, because missing height and size are informative (EDA 03).
- **CV for model building:** 5-fold GroupKFold by airport on 2016–2025 (reports without an airport as their own
  groups), seed 42; every data-dependent step fit inside the folds.
  Why: reports at one airport share reporting and inspection practices.
- **Primary metric:** log loss (proper). Secondary: calibration (by decile, slope), Brier score, AUC.
- **Comparing models:** paired bootstrap over airports of the per-airport log-loss difference (B = 10,000, seed 42);
  Holm across candidates when a round has several.
- **Effects and their CIs:** on 2016–2025, Wald 95% CIs with SEs clustered by airport (sensitivity: by operator);
  these are exploratory, because the model is chosen on the same data. **Confirmatory effects:** the final, frozen
  specification refitted on Jan–Aug 2026 alone, whose CIs involve no selection. For a GBM, effects are average risk
  differences or partial dependence with bootstrap CIs. Multiple testing: Benjamini–Hochberg FDR (q < 0.05) across
  the factor-level tests.
- **Decisions:** no fixed thresholds, δ or stopping rule (project rule since 2026-11-27); each step is judged
  from the evidence.
- **Goal (judged):** a calibrated model of damage risk with interpretable effects for each factor, whose main effects
  reproduce in direction and rough size on the 2026 confirmation set.
- **Key limitation:** reports are selected on the outcome (damaging strikes are more likely to be reported and
  inspected, EDA 02). If that selection also depends on a factor (e.g. airborne strikes reported mainly when damage is
  found), its odds ratio is biased.

### Q3 How costly is a damaging strike, and what drives repair cost? (approved 2026-12-02, closed 2026-12-02)
- **Type:** inference and prediction of repair cost given a costed strike (a severity model). Association, not causal
  effect. **Not** expected annual loss per airport (README plan, dropped by the user 2026-12-02): costs are reported
  for 17.5% of airline damaging strikes vs 37.9% for business and private owners, so a per-airport loss would mostly
  measure an airport's general-aviation share and cost-reporting propensity. Why: the severity question can be
  answered within the costed reports; the loss question cannot without untestable assumptions. **Main output
  (amended by the user 2026-12-02): expected repair cost by strike profile** (e.g. species or size group × phase ×
  aircraft class) with CIs; next-year per-airport cost prediction is not a goal (single strikes dominate airport-year
  totals: log entry "How predictable is total reported repair cost").
- **Outcome:** log of `cost_repairs_infl_adj` (repair cost only; `cost_other*` is a different mechanism). Why: the cost
  is heavy-tailed (top 1% of costed strikes hold about half of total cost, EDA 03); dollar-scale means are
  back-transformed from the predictive distribution ($\exp(\mu + \sigma^2/2)$ or a smearing correction).
- **Not predictors (post-outcome, recorded with or after the cost):** damage level, `dam_*`, ingestion flags, `aos`,
  `cost_other*`, `effect`, remains handling, reporter. **Operator type is a covariate:** it drives cost (aircraft type)
  and is the observed selection variable.
- **Data split:** EDA and model building on costed airplane reports 1990–2023 (about 4,650); **holdout: costed reports
  January 2024 – August 2026** (about 340), used once at the end. September 2026 onward is excluded (incomplete, as in
  Q2). Why: time-based, and the cost outcome of 2024–2026 has never been modelled (Q1 and Q2 used those years for counts
  and damage, not cost; the original EDA showed only aggregate cost shares including 2024–25).
- **Holdout limits (pre-stated):** costs may be entered with a lag (65 costed reports in Jan–Aug 2026, about 100 a year
  vs 110–240 before), so 2026 calibration is checked separately from 2024–25. About 340 reports give a usable
  out-of-time prediction check but little power for effects: a non-significant refit effect is not evidence of
  non-replication.
- **CV:** 5-fold GroupKFold by airport (reports without an airport as their own groups), seed 42; every data-dependent
  step inside the folds.
- **Primary metric:** mean CRPS of the out-of-fold predictive distribution of log cost (lower is better; closed form for
  Gaussian predictive distributions, sample-based energy form otherwise). Why: proper, scores the predicted spread that
  the dollar-scale mean depends on, robust to outliers, and stays valid if the model class changes (as in Q1).
  Secondary: RMSE and R² of log cost; median absolute log error; dollar-scale calibration (Σ predicted mean cost /
  Σ observed) overall, by mass class and by predicted decile; 95% interval coverage; **profile-level (added
  2026-12-02):** cost capture (normalised Gini of observed cost ordered by predicted expected cost; share of observed cost
  in the top 10% and 20% of reports), with group-bootstrap CIs. Why: the output is expected cost by profile, whose
  quality is calibration and discrimination between profiles, not per-report R² (ceiling ≈ 0.27 with pre-strike
  information).
- **Comparing models:** paired bootstrap over airport groups of the per-report CRPS difference (B = 10,000, seed 42);
  95% percentile CI; two-sided p; Holm across candidates when a round has several.
- **Model building:** start with the mean log cost (no-skill) and a linear model on log cost with the Q2 strike
  characteristics plus era and operator type; scale with evidence (random effects for species and operator,
  heteroscedastic variance, interactions, a GBM as the flexible benchmark). The EDA checks whether cost in 2026 dollars
  still trends within 1990–2023, because the holdout forecast carries the last era's level forward.
- **Effects:** multiplicative effects on cost (exp of coefficients) with SEs clustered by airport; exploratory on
  1990–2023, confirmatory from the frozen specification refitted on the holdout; Benjamini–Hochberg FDR (q < 0.05)
  across the factor-level tests.
- **Decisions:** no fixed thresholds, δ or stopping rule; each step judged from the evidence.
- **Goal (judged; amended 2026-12-02):** expected cost by strike profile that is calibrated in dollars (overall, by
  mass class, by predicted decile) and discriminates between profiles (cost capture), with interpretable cost
  multipliers per factor; out-of-time quality on the holdout close to the CV estimate.
- **Key limitation:** cost reporting is selected on operator type and probably on cost itself (expensive events are
  more likely to be costed), so effects describe reported costs.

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
  [−17.7, −13.7]. Step scripts as run: git history (commit `e6ab25e`).
- **Tried, not adopted:** Step 2, discounted EB (older years weighted λ^(T−t)): CRPS −1.20% [−3.10, +0.64],
  p = 0.197. Better point forecasts (deviance −8.3%) but intervals too wide (coverage 0.967), because a shared ψ
  absorbs the drift. The airport-level change is mostly in carcass-found reports (reporting effort).

### Q2 (closed 2026-11-28)
- **Confirmation (Jan–Aug 2026, used once):** out-of-time log-loss skill 0.254, AUC 0.826, PR-AUC 0.369, calibration
  0.99; final vs logistic −5.2% [−6.9, −3.4]. Refit on 2026: size, number struck, height and aircraft class replicate
  (q ≤ 0.02); phase and season keep direction but are not significant; "unknown" levels do not replicate.
- **Protocol:** approved 2026-11-28.
- **EDA:** done 2026-11-28 (log entry "EDA (exploratory): Q2 damage on airplane strike reports", notebook 06);
  98,061 reports, 6.7% with damage.
- **Baseline:** no-skill (training-fold damage rate): log loss 0.2461, PR-AUC 0.066. (log: 2026-11-28 Q2 Step 1)
- **Current best:** logistic GLMM = the Step 1 fixed terms (categorical size, phase group, airborne height band with
  0–100 ft as the reference for all non-airborne reports, aircraft mass class, number struck, time of day, year) +
  month + random intercepts for species (τ̂ ≈ 1.05) and operator (τ̂ ≈ 0.53), fitted by the Laplace approximation (Step 4;
  fitter switched from variational Bayes 2026-11-28). Out-of-fold log loss 0.1771 (skill 0.281), AUC 0.854, PR-AUC
  0.443, calibration 1.001. Code `src/damage_model.py`, notebook 07. (log: 2026-11-28 Q2 Steps 2–4, fitter comparison)
- **Previous bests:** operator model 0.1777 (Step 3); species model 0.1803 (Step 2); logistic 0.1902 (Step 1).
- **Known weaknesses** (log: 2026-11-28 Diagnostics, Q2 month model): at or above the flexible benchmark (LightGBM
  +0.3% worse). Left: airport heterogeneity (≈ 0.7% in-sample; reporting practice; untestable in airport-grouped CV),
  small interactions that don't transfer out of fold, a uniform 2–3% under-forecast (recalibration worth 0.03%).
  Species and operator effects are exploratory (identification and reporting are selected by damage).
- **Code:** `src/damage_model.py`; notebook 07 reproduces the CV numbers and the 2026 confirmation (section 5).
  Step scripts as run: git history (commit `e6ab25e`).
- **Model search:** stopped 2026-11-28 (nothing left to improve meaningfully; see log).
- **Next question:** Q3, cost modelling (protocol approved 2026-12-02).

### Q3 (closed 2026-12-02)
- **Reported performance (holdout Jan 2024 – Aug 2026, 321 reports, used once):** CRPS −18.6% [−22.7, −14.4] vs
  no-skill (CV −16.0%); R² 0.283; dollar calibration 2024–25 0.96 [0.62, 1.69], overall 0.52 because one $60M A-330
  Canada goose strike (Jan 2026) holds 52% of holdout cost (1.05 without it); intervals too narrow out of time (coverage
  0.433 / 0.729 / 0.919); typical 2025–26 costs 25–35% below prediction (possible entry lag); interaction gain over A not
  confirmed (−0.3% [−1.5, +0.9]); size, engine, number struck replicate (BH q ≤ 0.038). (log: Q3 holdout confirmation)
- **Code:** consolidated 2026-12-02 in `src/cost_model.py` (tests pass); notebook 09 reproduces the logged CV numbers and
  writes the effects, the profile table (`results/tables/09_profile_costs.csv`) and the holdout tables.
- **Protocol:** approved 2026-12-02 (with amendments: CRPS primary, holdout to Aug 2026, operator type
  as covariate, post-outcome exclusions listed).
- **EDA:** done 2026-12-02 (log entry "EDA (exploratory): Q3 repair cost of costed airplane strikes", notebook 08);
  4,680 costed airplane reports 1990–2023, log cost ≈ Gaussian (SD 2.24), residual SD grows with aircraft size.
- **Baseline:** no-skill (training-fold mean and SD of log cost): CRPS 1.258 [1.230, 1.286], RMSE 2.239.
  (log: 2026-12-02 Q3 Step 1)
- **Final model (model search stopped 2026-12-02):** mixed model with phase × mass interaction (Step 5 I): the Step 1 fixed effects
  (mass class, engine type, animal size, number struck, phase group, Q2 nested height band, time of day, operator type,
  era) + 12 phase group × mass class (1, 2, 3, 4–5) interaction terms + crossed random intercepts for aircraft type
  (τ̂ 0.40) and species (τ̂ 0.42, "Unknown bird" sizes as levels), exact Gaussian REML; predictive distribution
  $\hat\mu_i$ + class-specific (mass 1, 2, 3, 4–5) empirical inner-fold OOF residuals; dollar mean by smearing within
  class. CRPS 1.0571, −0.42% [−0.80, −0.04] vs A; R² 0.274; Gini 0.730, top-10% capture 0.523; dollar calibration 1.017
  (by class 0.96–1.20); 95% coverage 0.952. Code `src/cost_model.py`.
- **Flexible benchmark:** tuned CatBoost with every pre-strike feature: CRPS −0.85% [−1.61, −0.20] vs A, −0.44% vs I,
  R² 0.280, Gini 0.730; restricted to A's information −0.12% vs I. (log: 2026-12-02 Q3 Step 3, diagnostics of I)
- **Previous bests:** Step 3 A (mixed model without the interaction) CRPS 1.0615, Gini 0.714; Step 2 (linear +
  empirical residuals by class) CRPS 1.0850; Step 1 (linear, Gaussian) 1.091.
- **Known weaknesses** (log: 2026-12-02 Diagnostics of I; dollar noise diagnostics):
  1. Segment dollar calibration can't be checked closer than about ±25–50% for a few hundred reports (simulated under
     the model: approach 0.81–1.24, en route 0.56–1.54); airport-group bootstrap CIs of dollar calibration can be too
     narrow in small segments. Approach 1.29, en route 1.76, business 1.35 are nominal only (p 0.017–0.032; BH: none
     of 29 segments).
  2. Unknown animal size (139 reports, 0.7% of cost): dollar calibration 3.15 (simulated range 0.51–2.17, p = 0.001),
     log mean right, thinner tail than their class. Kept in training (dropping them changes nothing for the rest: CRPS
     +0.06% [−0.04, +0.16]); unknown-size profiles are left out of the profile output (user, 2026-12-02).
  3. Headroom ≤ 0.44% CRPS (CatBoost with extra features); no remaining mean interaction (p ≥ 0.29); no drift;
     airport, month ≈ 0.
- **Tried, not adopted:** Step 4, spread model by phase and mass class on A: CRPS −0.04% [−0.14, +0.07], phase dollar
  calibration still 0.80–1.89, by class worse (log: Q3 Step 4). Step 6, the same spread with class shapes on I: CRPS
  −0.07% [−0.13, −0.01], overall dollar calibration 1.12, ground 1.33 (log: Q3 Step 6).
- **Deliverables:** executive summary `results/executive_summary.md` and `.html` (2026-12-02); dashboard dropped by
  the user.

## Conventions
- **Environment:** project `.venv`; Jupyter kernel `bird-strike-risk`. Install anything into `.venv` only,
  never into the global Python.
- **Run order:** `src/download_data.py` → `src/cleaning.py` → `src/load_traffic.py`; then the notebooks; then
  `python -m src.summary_figures` and `python src/render_summary.py` for the executive summary.
  `python -m pytest` must pass.
- **Helpers:** `src/cost_model.py::add_cost_model_columns, fit_mixed, cross_validate, score_predictive`;
  `src/filters.py::drop_holdout` right after loading data, and `filter_rows` for every other row
  filter; `src/plots.py::set_plot_style, save_figure, label_line_ends`; `src/airport_year.py::build_airport_year`;
  `src/rate_model.py::forecast_scores, airport_rates`; `src/scoring.py::score_pmf, paired_bootstrap, grouped_bootstrap`; `src/damage_data.py::build_damage_table` (Q2 table; drops 2026);
  `src/cost_data.py::build_cost_table` (Q3 table, 1990–2023 by default).
- **Pitfalls:**
  - Store operations as int64; compute rates before multiplying by totals.
  - Rows keep `raw_row_id` for tracing back to the raw data.
  - To run notebooks headless, set `JUPYTER_PATH=.venv/share/jupyter`: nbconvert resolves from the user
    site-packages and otherwise can't find the `bird-strike-risk` kernel.
