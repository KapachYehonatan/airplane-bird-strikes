# Wildlife Strike Risk: Executive Summary

**Question:** where and when is wildlife-strike risk highest, and where should the wildlife-control budget go?

**Data:** FAA Wildlife Strike Database (361k US reports, 1990–2026) and FAA airport traffic counts.

## Bottom line

- **A few dozen airports stand out.** 34 of 516 towered airports report strikes at more than twice the national rate,
  even at the low end of their uncertainty range.
- **Repair cost comes from large animals and from departures, not from the small birds behind most strikes.**
- **Budget on averages.** A single strike's cost can't be predicted; the cost of many strikes can.

## 1. Where: airports with the highest reported strike rates (2023)

| Airport | Strikes per 10,000 operations | 95% range |
|---|---|---|
| Southwest Florida (RSW) | 16.0 | 12.0–21.3 |
| Tweed New Haven (HVN) | 14.7 | 10.4–20.3 |
| Memphis (MEM) | 14.2 | 10.7–18.5 |
| Sioux City (SUX) | 14.1 | 9.7–19.8 |
| Kansas City (MCI) | 14.0 | 10.4–18.5 |
| Sacramento (SMF) | 13.7 | 10.4–18.1 |
| **National rate** | **2.8** | |

- **The forecast held on held-out 2024–25 data.** Its error was 15% smaller than simply carrying last year's
  rate forward, and 94% of airport-years fell inside the 95% ranges.
- **Airport rates shift by roughly a quarter from year to year,** so the ranking needs a yearly refresh.
- **The exact order is uncertain:** neighbouring airports' ranges overlap.

## 2. When strikes happen and what makes them damaging

- **Timing:** strikes peak July–October, but *damaging* strikes peak in the spring and autumn migrations (April and
  October).
- **Odds of damage once a strike happens** (confirmed on 2026 data):

| Factor | Damage odds |
|---|---|
| Large animal vs small | ×11 |
| Medium animal vs small | ×9 |
| 2–10 animals vs one | ×1.9 |
| Above 10,000 ft vs 0–100 ft | ×7 |
| Small aircraft vs airliner | ×1.6–2.5 |

## 3. What a damaging strike costs on airliners (2026 dollars)

| Animal | Flight phase | Repair cost of a damaging strike | 95% range | Share of strikes that damage | Expected cost per strike |
|---|---|---|---|---|---|
| Large | Climb | $1.26M | $0.98–2.21M | 52% | $652k |
| Large | Ground roll | $0.91M | $0.65–1.60M | 17% | $157k |
| Large | Approach | $0.38M | $0.30–0.66M | 38% | $145k |
| Medium | Climb | $0.66M | $0.52–1.18M | 21% | $136k |
| Medium | Approach | $0.18M | $0.14–0.27M | 13% | $24k |
| Small | Approach | $0.13M | $0.10–0.23M | 2% | $2.5k |

On light aircraft, a damaging strike costs $6k–38k.

**Where the money goes** (2016–2023 strike mix):

| Group | Share of strikes | Share of expected repair cost |
|---|---|---|
| Large animals | 8% | 56% |
| Small animals | 76% | 16% |
| Climb / departure phase | 14% | 43% |
| Large animals in climb, airliners | 0.8% | 23% |

- **Single strikes vary widely.** A large-animal climb strike on an airliner has a median cost of $150k, but 80% of
  such strikes fall between $8k and $2.4M.
- **The cost model held on 2024 – Aug 2026 data:**
  - Its ranking of strikes by cost was as accurate as in development.
  - Its predicted 2024–25 cost total was 4% below the actual total.
  - One $60M Airbus A330 goose strike (January 2026) made up half of all cost in that period.

## Recommendations

1. **Focus airport attention on the high-rate group** (34 airports above twice the national rate) and refresh the list
   every year. Check whether a high rate reflects reporting effort before acting on it.
2. **Target large animals** (deer, geese, raptors, vultures) over the small birds that make up most strikes.
3. **Prioritise departure paths and runways at airports with airliner traffic:** climb strikes are 14% of strikes but
   43% of expected repair cost.
4. **Concentrate seasonal effort on the April and October migrations,** when damaging strikes peak.
5. **Improve cost reporting.** Costs are recorded for only 25% of damaging strikes; complete records would allow
   airport-level repair budgets.

## Limits

- **Reporting is voluntary.** Airport rates mix wildlife risk with how actively each airport reports strikes.
- **Cost figures are probably too high.** Costs are more often reported for expensive events, so the comparison
  between strike types is more reliable than the dollar amounts.
- **Results are associations.** This analysis does not show which control measures work.
- **The held-out data were not fully fresh.** Part of 2024–25 had been seen in earlier work; only 2026 was never
  analysed before.

*Methods and every modelling step: [README](../README.md) and [analysis log](analysis_log.md).*
