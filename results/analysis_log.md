# Analysis log

## 2026-11-27 Q1 restarted
- **Why:** the user found the first Q1 attempt (airport ranking and forecast, 2026-11-22 to 2026-11-23) hard to
  follow; the model choices were not clear. Its code, notebook 04, results and full log are archived in git commit
  `67a6863` and removed from the project.
- **New holdout (project-wide):** incident years 2024–2026, excluded from all EDA and modelling until each
  question's final confirmation.
- **Already seen (caveat for every later result):**
  - The first attempt analysed 2016–2025 and used 2024–25 as its holdout twice. Known results on 2024–25 for its
    final model: R² (deviance) 0.862, 95% coverage 0.84, national level under-forecast by 7%.
  - Its findings are known and can steer the restart (e.g. local traffic share and flyway explained most
    between-airport differences; counts are overdispersed). Any such choice must be re-motivated by evidence
    from the training years.
  - EDA notebooks 01–03 covered 1990–2025 and are rerun without 2024–2026.
  - 2026 has never been analysed.

## 2026-11-27 EDA (exploratory): notebooks 01–03 rerun without the holdout
- **Data:** incident years up to 2023 only (296,741 cleaned reports; notebook 03 uses 2016–2023, 125,796 reports).
  `src/filters.py::drop_holdout` removes 2024–2026 right after loading. Cleaning still runs on all rows; it applies
  fixed rules and fits nothing.
- **What changed compared with the 1990–2025 version** (all conclusions and modelling implications stay the same):
  - Growth since the early 1990s: all reports 7.8x (was 9.7x), damaging reports 1.8x (was 2.3x).
  - Undetermined severity among damaging reports since 2017: 74–85% (was 80–85%).
  - Time of strike: the drop to 57% in 2024–25 was holdout data and is removed. Within 2016–2023, completeness
    rose from under 60% (2016–2018) to 87–93% (2020–2023).
  - Damage share: small 3.0%, medium 19.3%, large 43.6% (was 2.9 / 19.1 / 43.4%); airborne 9.5% vs ground 5.0%
    (was 9.0 vs 4.8%).
  - Costed strikes in the 2016–2023 window: 1,185 (was 1,468); the top 1% hold 49% of repair cost (was 48%).

## 2026-11-27 Q1 protocol approved
- **Structure check (2016–2023, no outcome patterns):** 516 ATADS airports with operations in every year
  (4,128 airport-years, no duplicate keys). Strike IDs link to ATADS through OurAirports ICAO codes for all of them,
  including 22 in Alaska, Hawaii and the territories; Palm Beach needs the KDJT/DJT → PBI alias. About 81% of
  strike rows link to a sample airport.
- **Protocol:** see the project `CLAUDE.md` (Q1). Rolling-origin CV (test years 2019–2023), primary metric mean
  CRPS, paired bootstrap over airports with Holm, δ = 3%, success = beats the naive forecast by ≥ δ and 95% coverage
  0.93–0.97. Final confirmation on 2024–2025; the user dropped the 2026 check.
