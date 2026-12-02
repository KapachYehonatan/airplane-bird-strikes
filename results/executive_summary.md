# Wildlife Strike Risk: Executive Summary

**Question:** where and when is wildlife-strike risk highest, and where should the wildlife-control budget go?

**Data:** FAA Wildlife Strike Database (361k US reports, 1990–2026) and FAA airport traffic counts.

## Bottom line

- **A few dozen airports stand out.** 34 of 516 towered airports report strikes at more than twice the national rate,
  even at the low end of their likely range.
- **Repair cost comes from large animals and from take-offs, not from the small birds behind most strikes.**
- **Budget on averages.** A single strike's cost can't be predicted; the cost of many strikes can.

## 1. Where: airports with the highest reported strike rates

![The 15 airports with the highest strike rate in 2023](figures/summary_top_airports.png)

Dot: the airport's estimated rate. Bar: its likely range (the true rate lies inside with 95% confidence).

- **The forecast held when checked on 2024–25 data it had not seen.** Its error was 15% smaller than simply repeating
  each airport's previous-year rate, and the actual count fell inside the forecast's likely range for 94% of airports.
- **Airport rates shift by roughly a quarter from year to year,** so the ranking needs a yearly refresh.

## 2. When strikes happen and what makes them damaging

![Share of the year's strikes by month, all strikes vs damaging strikes](figures/summary_seasonality.png)

- **Timing:** strikes peak July–October, but *damaging* strikes peak during the spring and autumn migrations (April and
  October).
- **How much more likely damage is, once a strike happens** (confirmed on 2026 data):

| Factor | Odds of damage |
|---|---|
| Large animal vs small | ×11 |
| Medium animal vs small | ×9 |
| 2–10 animals vs one | ×1.9 |
| Above 10,000 ft vs 0–100 ft | ×7 |
| Small aircraft vs airliner | ×1.6–2.5 |

## 3. What strikes cost on airliners (2026 dollars)

Most strikes cause no damage, so two numbers matter:

- **Repair cost if damaged:** the average repair bill when a strike of this kind does cause damage.
- **Average cost per strike:** that repair cost × the share of such strikes that cause damage. This is the amount to
  budget for each strike of this kind.

| Animal | Flight phase | Repair cost if damaged | Uncertainty of that average | Strikes that cause damage | Average cost per strike |
|---|---|---|---|---|---|
| Large | Take-off climb | $1.26M | $0.98–2.21M | 52% | $652k |
| Large | Ground roll | $0.91M | $0.65–1.60M | 17% | $157k |
| Large | Approach | $0.38M | $0.30–0.66M | 38% | $145k |
| Medium | Take-off climb | $0.66M | $0.52–1.18M | 21% | $136k |
| Medium | Approach | $0.18M | $0.14–0.27M | 13% | $24k |
| Small | Approach | $0.13M | $0.10–0.23M | 2% | $2.5k |

Uncertainty: the true average lies in this range with 95% confidence. Single strikes vary far more: a large-animal
take-off strike on an airliner has a median repair cost of $150k, but 80% of them fall between $8k and $2.4M.

On light aircraft, a damaging strike costs $6k–38k.

![Share of strikes vs share of repair cost, by animal size and flight phase](figures/summary_cost_shares.png)

Grey: share of all airplane strikes in 2016–2023. Orange: share of the repair cost those strikes are expected to cause.
Large animals hitting airliners during take-off climb alone are 0.8% of strikes and 23% of the cost.

## 4. How the predictions work

Three models, each fitted on past years and checked on later years it had not seen.

### Airport strike forecast

- **Predicts:** next year's reported strikes at each airport, and its strike rate.
- **Uses:** the airport's own strike history (recent years count most) and next year's traffic. Airports with few
  strikes are pulled toward the national rate, so one bad year doesn't top the list.
- **How good (2024–25):** 15% more accurate than repeating last year's rate; national total within 3%.

### Damage risk of a strike

- **Predicts:** the chance that a strike damages the aircraft.
- **Uses:** animal size, number of animals, flight phase and height, aircraft size, time of day and month, plus how
  damaging each species' and each airline's past strikes have been.
- **How good (2026):** it ranks a damaging strike above a harmless one 83% of the time, and the predicted number of
  damaging strikes matched the actual number within 1%.

### Repair cost of a damaging strike

- **Predicts:** the repair cost and its likely spread.
- **Uses:** animal size and number, flight phase and height, aircraft size and engine type, time of day, operator type
  (airline or private owner), plus how costly past strikes on each aircraft model and with each species have been.
- **How good (2024 – Aug 2026):** it ranked strikes by cost as well as in development, where the 10% of strikes it
  rated most expensive held about half of all repair cost. Its 2024–25 cost total was 4% below the actual total; one
  $60M Airbus A330 goose strike (January 2026) made up half of all cost in the period.

## Recommendations

1. **Focus airport attention on the high-rate group** (34 airports above twice the national rate) and refresh the list
   every year. Check whether a high rate reflects reporting effort before acting on it.
2. **Aim control measures at the large species behind costly strikes:** geese, vultures, ospreys, eagles, herons, deer
   and coyotes. For example: habitat and attractant management (water, food, cover), fencing against mammals, and
   dispersal. Small birds cause most strikes but little of the cost.
3. **Prioritise departure paths and runways at airports with airliner traffic:** take-off climb strikes are 14% of
   strikes but 43% of expected repair cost.
4. **Concentrate seasonal effort on the April and October migrations,** when damaging strikes peak.
5. **Improve cost reporting.** Costs are recorded for only 25% of damaging strikes; complete records would allow
   airport-level repair budgets.

## Limits

- **Reporting is voluntary.** Airport rates mix wildlife risk with how actively each airport reports strikes.
- **Cost figures are probably too high.** Costs are more often reported for expensive events, so the comparison
  between strike types is more reliable than the dollar amounts.
- **Results are associations.** This analysis does not show which control measures work.

*Methods and every modelling step: [README](../README.md) and [analysis log](analysis_log.md).*
