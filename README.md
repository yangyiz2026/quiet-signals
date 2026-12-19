# Quiet Signals: Do Markets Read Government Databases?

**Theme:** External Information and Market Behavior

Two public government databases change every day without press releases:
the clinical-trial registry (ClinicalTrials.gov) and the FDA's records of
drug shortages and recalls. This project asks whether stock prices react
when they change.

- **Study A.** When a company pushes back a trial's expected completion
  date, does its stock underperform?
- **Study B.** When a drug maker has a shortage or recall, do competing
  makers of the same drug outperform?

## Answer in one paragraph

**No, not in a way that survives careful testing.** A naive event study
finds three "significant" effects: delays hurt (−2.6% over 3 months),
accelerations help (+3.0%), and shortage competitors gain (+3.6%). All
three disappear when each event is compared with the *same firms* on
placebo dates. The delay effect was mostly the normal skew of small-cap
returns. The shortage effect was a 2026 rally in generic-drug stocks that
happened to coincide with the shortage dates. The markets showed no
reaction on the day either database changed. With 1,639 delay events and
2,409 recall-competitor events, we can rule out effects larger than about
3.3% (delays) and 0.6% (recall competitors) at 80% power. The most useful
output of the project may be the method: **three traps that would have
produced a false "yes,"** and the matched placebos that catch them.

![Naive vs matched estimates](results/figures/verdict.png)

*Grey: the naive estimate against zero. Dark: the event minus the same firms
on placebo dates. Bars are 95% bootstrap intervals. Three naive estimates
exclude zero. No matched estimate does.*

---

## Contents

1. [Why these questions](#1-why-these-questions)
2. [Data](#2-data)
3. [Method](#3-method)
4. [Study A results](#4-study-a-results-trial-delays)
5. [Study B results](#5-study-b-results-shortages-and-recalls)
6. [Three traps](#6-three-traps-and-how-the-placebos-catch-them)
7. [What this means](#7-what-this-means)
8. [Limitations](#8-limitations)
9. [Reproduce it](#9-reproduce-it)
10. [Repository layout](#10-repository-layout)

---

## 1. Why these questions

Markets are supposed to price public information quickly. Most tests of
this use loud events: earnings, FDA approvals, mergers. These two
databases are the opposite. They are public, free, and updated
constantly, but almost nobody reads them. That makes them a clean test of
*limited attention* (Hirshleifer & Teoh, 2003; DellaVigna & Pollet, 2009):
does information move prices only when someone points to it?

- A **trial delay** is a plausible bad-news signal. It often means slow
  enrollment, safety questions, or a redesign. It pushes back revenue and
  can force a cash-poor biotech to raise money.
- A **supply shock** at one manufacturer is a plausible good-news signal
  for its rivals. Generic drugs are near-identical, so lost supply from one
  maker should shift sales and pricing power to others.

## 2. Data

| Source | What we took | Size |
|---|---|---|
| **AACT** (CTTI's copy of ClinicalTrials.gov) | 42 archived snapshots, about quarterly, Jan 2017 – Dec 2026 | 262k–614k trials per snapshot |
| **openFDA drug shortages** | Every listed shortage, by product and company | 1,614 records, 236 drugs |
| **openFDA enforcement reports** | Every drug recall since 2012 | 18,207 recalls |
| **Drugs@FDA** | Who holds each approved drug application | 52,125 products |
| **CMS NADAC** | Weekly prices pharmacies pay, by product | 1.9M price records for 79 shortages |
| **Yahoo Finance** (via `yfinance`) | Daily prices for 654 tickers (stocks, ETFs, indices) | 1.38M rows, Jun 2015 – Dec 2026 |
| **Kenneth French Data Library** | Fama-French 5 factors + momentum | daily |

**How the trial histories were built.** ClinicalTrials.gov only shows the
current version of each record. AACT keeps monthly snapshots, but each is a
0.6–3 GB zip. We used HTTP range requests to read only 4 of the 52 tables
from each zip, about 14% of the bytes, and kept a 20–60 MB extract per
snapshot ([`snapshot_fetch.py`](src/quietsignals/trials/snapshot_fetch.py)).

## 3. Method

**Event study.** For each event we compute the *abnormal return*: the
stock's return minus what a market model predicts. The model is fitted on
trading days −250 to −31, so the event can't leak into it. Day 0 is the
first trading day on or after the information became public.

- Study A benchmark: the XBI biotech ETF. Robustness: S&P 500, and
  Fama-French 5 factors + momentum.
- Study B benchmark: each stock's home index (NIFTY 50, FTSE 100, DAX,
  SMI, CSI 300, S&P 500), because many generics makers trade abroad.

**Event definitions.**

- *Study A.* A trial's expected primary completion date was still in the
  future at one snapshot and moved by 3+ months by the next. Day 0 is when
  the new record was posted. Same-firm events within 5 days are merged.
  This gives 62,692 trial-level date changes and 10,514 firm-level events
  at 570 listed companies.
- *Study B.* Shortages are dated by FDA's first posting; recalls by FDA's
  enforcement-report date. Competitors are other listed holders of an
  approved application for the same molecule and route.

**Inference.** Every main result is tested three ways: a cross-sectional
t-test, the BMP test (robust to the event raising volatility), and a
bootstrap. Calendar-time portfolios handle events that cluster in time.
Cross-sectional splits get a Holm correction.

**Pre-registration.** Hypotheses were committed to git *before* any stock
return was computed ([`HYPOTHESES.md`](HYPOTHESES.md), commit `dbe41f1`).
Every later change is in its amendment log with a reason. All 24 judgment
calls are listed in [`docs/ASSUMPTIONS.md`](docs/ASSUMPTIONS.md), each with
the direction it biases the result.

## 4. Study A results: trial delays

![Study A CAR paths](results/figures/A_car_paths.png)

### Pre-registered tests

| Hypothesis | Result | Verdict |
|---|---|---|
| **A1** Delays are bad news | Mean CAR [0,+60] = −1.5% (p = 0.37). Winsorized −2.8% (p = 0.004). | Naive yes, **matched no** (see below) |
| **A2** Underreaction (slow drift, not day 0) | Day [0,+1] = −0.3% (p = 0.17). No day-0 reaction. | No reaction to drift *from* |
| **A3** Cash runway | Not tested: needs historical balance sheets, which aren't freely available. | Out of scope |
| **A4** Concentrated firms hurt more | ≤5 vs >5 active trials: medians −2.8% vs −2.9% (p = 0.71) | **No** |
| **A5** Low-attention firms hurt more | *Opposite sign*: low-volume firms +12.5% vs high-volume −8.3%, driven by lottery moves (16.8% of low-volume events gain >50% in 60 days, vs 1.8%). Against matched placebos: low-volume +3.7 pts (p = 0.12), high-volume −3.4 pts (p = 0.08). | **No** (suggestive reverse pattern) |
| **A6** Phase 3 delays matter more | Medians −3.7% vs −5.4% for Phase 1 (p = 0.60) | **No** |
| **A7** Enrollment shortfall | Too few events with both enrollment numbers (27 vs 79) | Underpowered |
| **P-A** Placebos | Big pharma delays: +0.6% (p = 0.008 naive), alpha 3.8%/yr with FF5 (p = 0.34) | Clustering artifact, as predicted |

### The matched placebo

Each delay event is compared with the same firm on 3 random dates that sit
at least 90 days from any of its real events. Same stock, same skew, same
method.

| | Delays | Same firms, random dates | Difference | p |
|---|---|---|---|---|
| Mean CAR [+2,+60] | −1.2% | +0.8% | −2.0 pts | 0.31 |
| Median | −3.2% | −2.8% | −0.4 pts | 0.42 |
| Share negative | 54.9% | 54.1% | +0.7 pts | 0.63 |
| Winsorized mean | −2.6% | −0.7% | −1.9 pts | 0.12 |

The "significant" negative median is what small-cap returns look like on
*any* date. Accelerations mirror this: +3.5 pts vs their placebo
(p = 0.10).

### Two more checks

- **Registry vs other channels.** The registry records when a sponsor
  *submitted* an update (private) and when it was *posted* (public). The
  median gap is 2 days; 41% of events have 3+ days. Neither date shows a
  reaction on days [−1,+1]. Both show about −5% drift over 60 days for this
  subset, which looks like the general small-cap pattern above.
- **Portfolios.** Raw calendar-time alphas are positive for *every* group,
  placebos included (+4% to +18% a year). That is survivorship: the price
  data only covers firms still listed today. Against an equal-weighted
  portfolio of the same survivor universe, delay firms earn +6.7%/yr
  (p = 0.22), and delay minus acceleration is −2.4%/yr (p = 0.75).

### One suggestive pattern (exploratory)

Delays drift down and accelerations drift up, but neither is significant
alone. Their spread, each net of its own placebo, is **−4.2 pts**
(95% CI −8.4 to −0.2, p = 0.04). This was not pre-registered, it's one of
several follow-up looks, and the interval nearly touches zero. It is a
hypothesis for new data, not a finding.

## 5. Study B results: shortages and recalls

![Study B CAR paths](results/figures/B_car_paths.png)

| Hypothesis | Naive | vs. same firms, ±180 days | Verdict |
|---|---|---|---|
| **B1** Shortage → competitors gain | +3.6% over 60 days (p < 0.0001) | −0.5 pts (p = 0.57) | **No** (period effect) |
| **B4** Shortage → affected firms lose | +3.2% (wrong sign, p = 0.10) | +2.3 pts (p = 0.28) | **No** |
| **B5** Recall → competitors gain | +0.3% over 20 days (p = 0.15) | +0.3 pts (p = 0.22) | **No** |
| **B5** Recall → recalling firm loses | +0.4% (p = 0.24) | −0.4 pts (p = 0.30) | **No** |
| **B2** Bigger effect when the drug matters more | Specialists vs giants: +0.3% vs +0.5%. ≤3 rivals vs more: +0.2% vs +0.3%. | — | **No** |
| **B6** Bigger effect for severe recalls | Class I vs II: +1.0% vs +0.2% (p = 0.18, Holm 1.0) | — | **No** |
| **B3** Prices rise after a shortage | −1.1% vs controls, months +1..+6 (p = 0.62, N = 55) | — | **No** |
| **P-B** Placebos | Labeling recalls: 0.0%. Random dates: +0.1%. | — | Clean |

**Why the shortage "effect" vanished.** The FDA list holds only *current*
shortages, so 70% of competitor events fall in 2026, and 12 firms account
for 61% of them. Those firms beat their home indices throughout 2026. On random dates near the real
events, they earned +4.1%, slightly *more* than on shortage dates (+3.6%).

**What prices did.** Shortage drugs did not get more expensive after FDA
posted the shortage. In the year *before*, though, their prices fell about
14% vs 8% for common generics (t ≈ 1.9, exploratory). That fits the view
that falling prices push makers out and cause the shortage, not the
reverse.

![NADAC price path](results/figures/B3_price_path.png)

## 6. Three traps, and how the placebos catch them

Each of these produced a "significant" result in this project that turned
out to be false.

1. **Skew.** Small-cap biotech returns have a long right tail. The
   *median* 60-day abnormal return is about −3% on any date. A sign test or
   median test against zero will "find" underperformance after almost any
   event. *Fix:* compare with the same firms on random dates.
2. **Survivorship.** Free price data covers only firms that still exist.
   Any portfolio of them looks great in hindsight (up to +18% a year here,
   including placebos). *Fix:* benchmark against the same survivor
   universe.
3. **Clustered timing.** When events bunch up in one period (shortages in
   2026) or one firm posts hundreds of them (big pharma), a sector move or
   a few firms' luck looks like an event effect. *Fix:* placebo dates near
   the real ones, and calendar-time portfolios.

## 7. What this means

- **Markets did not react on the day either database changed.** Either the
  information was already known (companies disclose delays in earnings
  calls and 10-Qs), or it isn't worth much.
- **No slow drift survives either.** So this is not an "ignored signal"
  story. A trader reading these databases would not have made money on
  average, after accounting for skew, survivorship and timing.
- **For generics makers, single-drug shocks are immaterial.** Even
  specialists and drugs with few rivals show nothing. Most listed generics
  makers sell hundreds of products.
- **The spread between delays and accelerations** is the one thread worth
  pulling with new data.

## 8. Limitations

- **Survivorship.** Firms delisted before Dec 2026 are missing. This biases
  Study A *against* finding underperformance, since failed biotechs are the
  likeliest losers. A database that keeps delisted stocks (such as CRSP)
  would fix it.
- **Quarterly snapshots.** If a record changed twice between snapshots, it
  is dated to the later posting. This blurs day-0 effects.
- **Cash runway (A3)** is out of scope, for lack of free historical
  balance sheets.
- **Shortage history** is limited to current shortages. Recalls fill the
  gap, but they are a different kind of shock.
- **Molecule matching** merges extended- and immediate-release versions.
- **NADAC** covers retail drugs, not most hospital injectables.

Full list, with bias directions: [`docs/ASSUMPTIONS.md`](docs/ASSUMPTIONS.md).

### Future work

- **Remove survivorship** with price data that includes delisted firms
  (CRSP or similar), then rerun Study A unchanged.
- **Test cash runway (A3)** by adding quarterly cash and burn rate
  (Compustat or SEC XBRL filings).
- **Confirm the delay-minus-acceleration spread** on events after
  December 2026, as a true out-of-sample test.
- **Monthly snapshots** to sharpen event dates.

## 9. Reproduce it

```bash
pip install -e ".[dev]"
make test        # 8 engine tests on synthetic data with known answers
make data-b      # openFDA + Drugs@FDA downloads (cached)
make events-a    # needs AACT snapshots, see below
make events-b
make study-a     # needs prices, see below
make study-b
make report      # headline table + verdict figure
```

**AACT snapshots.** Create a free account at
aact.ctti-clinicaltrials.org. For each snapshot date in
[`data/manual/aact_snapshots.csv`](data/manual/aact_snapshots.csv), copy
the Flat Text Files download link (it expires in 5 minutes) into a text
file and run:
`python -m quietsignals.trials.snapshot_batch links.txt`

**Prices.** Run [`local_download/download_prices.py`](local_download/download_prices.py)
on your own machine. It fetches one ticker every 2 seconds and stops
politely if rate-limited. Copy `prices.csv` to `data/raw/prices/`. Any
price file with the same columns can replace it without changing the
analysis.

**Sponsor list.** `make events-a` expects the public NASDAQ/NYSE/AMEX
listing snapshot from github.com/rreichel3/US-Stock-Symbols in
`external/US-Stock-Symbols`.

## 10. Repository layout

```
HYPOTHESES.md                      pre-registration + amendment log
docs/ASSUMPTIONS.md                every judgment call and its bias direction
src/quietsignals/
  eventstudy/                      abnormal returns, tests, portfolios (unit-tested)
  trials/                          Study A: snapshots, events, sponsor matching, analysis
  shortages/                       Study B: openFDA, recalls, competitors, NADAC, analysis
  report.py                        headline table and verdict figure
  common/                          cached HTTP, price loading
data/manual/                       hand-checked mappings (sponsors, manufacturers, snapshots)
results/tables/                    every number in this README
results/figures/                   every chart in this README
tests/                             engine tests with planted effects
local_download/                    price script to run on your own machine
```

### Key tables

| File | Contents |
|---|---|
| `headline.csv` | Naive vs matched estimates, CIs, MDEs |
| `A_main.csv`, `A_placebo.csv` | Study A event tests by window |
| `A_matched_placebo_delay.csv` | Delay vs same firms on random dates |
| `A_portfolio_survivor_matched.csv` | Portfolios vs survivor universe |
| `A_cross_section.csv`, `A_robust_tests.csv` | A4–A7 splits |
| `A_robustness.csv` | 9 alternative specifications |
| `B_main.csv`, `B_time_matched_placebo.csv` | Study B event tests and placebos |
| `B3_price_channel.csv` | Drug price response |

---

*Data notes. Yahoo Finance prices were downloaded through `yfinance` for
personal, non-commercial research. AACT data © CTTI, used under its terms.
openFDA, Drugs@FDA, CMS NADAC and the French library are public.*
