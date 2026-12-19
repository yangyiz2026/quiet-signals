# Pre-registered hypotheses

> **Status: FROZEN 2026-12-19, before any stock returns were computed.** Commit this file *before* computing any stock returns.
> The commit timestamp is the proof that hypotheses came before results.
> Later changes go in the amendment log at the bottom, with reasons.

## Common setup

- **Abnormal returns:** market model, estimated on trading days [-250, -31].
  Benchmarks: XBI (biotech) for Study A; the stock's home-market index for
  Study B. Fama-French factors in robustness checks.
- **Event day 0:** the first trading day on or after the date the
  information became **public** (posting date), never the date of the
  underlying decision.
- **Windows:** [0, +1] for the immediate reaction; [+2, +20] and [+2, +60]
  for drift.
- **Inference:** BMP test plus bootstrap for event-level results;
  calendar-time portfolio alpha with Newey-West errors as the main test
  that handles clustering. Holm correction across each family of
  cross-sectional splits.
- **Significance:** 5%, two-sided. Effect sizes and confidence intervals
  are reported whether or not results are significant.

## Study A: clinical-trial completion date delays

**Event:** a registry update that moves a trial's primary completion date
later by at least 3 months (sensitivity: 1, 6, and 12 months).
**Sample:** industry-sponsored interventional trials, sponsor mapped to a
listed company.

**Detection:** 42 AACT snapshots, about quarterly, Jan 2017 to Dec 2026.
For each pair of consecutive snapshots, a trial has an event if its
record was re-posted in between and its *anticipated* primary completion
date moved. Day 0 is the record's `last_update_posted` date in the later
snapshot. When one firm has several events in a week, they are merged
into one firm-event (the largest delay is kept).

| ID | Hypothesis | Prediction |
|----|------------|------------|
| A1 | Delays are bad news | Mean CAR over [0, +60] < 0 |
| A2 | Underreaction | Most of the effect is in [+2, +60], not [0, +1] |
| A3 | Cash runway | More negative for firms with < 18 months of cash |
| A4 | Concentration | More negative for firms with few active programs; near zero for large pharma |
| A5 | Attention | More negative for small caps and firms with low analyst coverage |
| A6 | Phase | Phase 3 delays matter more than Phase 1 delays |
| A7 | Enrollment | More negative when actual enrollment lags planned enrollment |
| P-A | Placebo | Dates moved *earlier* and large-pharma delays show no negative CAR |

## Study B: drug shortages and competing producers

**Event:** FDA first posts a shortage for a generic drug. Within that
shortage, a *competitor* is a listed company with the same drug marked
available. An *affected firm* is one marked unavailable.

| ID | Hypothesis | Prediction |
|----|------------|------------|
| B1 | Competitors gain | Mean competitor CAR over [0, +60] > 0 |
| B2 | Materiality | The effect grows with the drug's estimated share of the competitor's revenue |
| B3 | Price channel | Competitor NADAC prices for the drug rise after the shortage |
| B4 | Affected firms lose | Affected firms show negative CAR (supply-shock trigger) |
| P-B | Placebo | Random dates, or shortages caused by demand spikes, show no competitor gain |

**Extension: recall-triggered supply shocks.** Because the shortage list
covers only current shortages, we add FDA recall enforcement reports
(2012 onward) as a second trigger. Event: a Class I or II recall of a
prescription drug by a listed manufacturer, dated by FDA's enforcement
report date. Competitors: other listed holders of an approved
application for the same active ingredients and route (Drugs@FDA).

| ID | Hypothesis | Prediction |
|----|------------|------------|
| B5 | Recall spillover | Competitor CAR over [0, +20] > 0; recalling firm CAR < 0 |
| B6 | Recall severity | Effects larger for Class I and sterility/cGMP recalls than for labeling recalls |

**Expected power problem (stated in advance):** most producers are large
conglomerates, private, or listed abroad. We expect B1 to be underpowered
and B3 to be the most informative test.

## Known data limitations (stated before results)

1. openFDA lists **current** shortages. Resolved shortages are mostly
   gone (61 of 1,614 records as of 2026-12-18), so the event sample is
   biased toward long-lasting shortages.
2. Shortage availability flags are current values, not values on the
   posting date.
3. Free price data (Yahoo) leaves out delisted stocks, which biases Study
   A *against* finding underperformance. CRSP fixes this if available.

## Amendment log

| Date | Change | Reason |
|------|--------|--------|
| 2026-12-19 | Event filter changed from "old date labelled Anticipated" to "old date still in the future at the earlier snapshot". | A normalization bug blanked the date-type field in the 10 newest snapshots. The new rule needs no type field, agrees with the label 100% of the time where both exist, and drops stale past-dated records that are paperwork cleanup rather than news. Made before any returns were computed. |
| 2026-12-19 | **Post-results additions (exploratory, not pre-registered).** (1) Survivor-matched benchmark for calendar-time portfolios. (2) Sign test and medians. (3) Matched random-date placebo, same firms (Study A). (4) Time-matched placebo, same firms within ±180 days (Study B). (5) Delay-minus-acceleration spread. | First results showed positive portfolio alpha in *every* group, including placebos: the survivorship bias stated in "Known data limitations". Shortage events cluster in 2026. These checks hold firm, period and method fixed. Pre-registered tests are reported unchanged alongside them. |
