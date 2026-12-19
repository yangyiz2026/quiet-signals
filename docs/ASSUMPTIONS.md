# Assumptions and judgment calls

Every choice that could change a result is listed here, with the reason
and the expected direction of bias. "Bias against" means the choice makes
it *harder* to find the hypothesized effect, so a positive finding is more
credible and a null is less conclusive.

## Shared

| # | Assumption | Why | Effect on results |
|---|---|---|---|
| S1 | Abnormal returns from a market model fitted on days [-250, -31]. | Standard (MacKinlay 1997). The 30-day gap keeps pre-event drift out of the fit. | Neutral. Robustness: market-adjusted, Fama-French 5 + momentum. |
| S2 | Day 0 = first trading day on or after the public posting date. | Information can only be traded once public. A Saturday posting is tradable Monday. | Neutral. |
| S3 | Calendar-time portfolio alpha is the headline test. | Event-level t-tests assume independent events. Biotech returns are correlated, and one firm can post many updates. The dry run on random data showed the big-pharma placebo "significant" at p = 0.03 for this reason. | Conservative: wider, honest standard errors. |
| S4 | Holm correction within each family of cross-sectional splits. | Slicing many ways finds something by chance. | Conservative. |
| S5 | Hypotheses frozen in git before any returns were computed (commit `bbdbcaf`). One amendment, logged with its reason, also before results. | Prevents fitting the story to the data. | — |

## Study A: trial delays

| # | Assumption | Why | Effect on results |
|---|---|---|---|
| A-1 | Snapshots about quarterly (42 total, Jan 2017 to Dec 2026). | Sponsors typically update records once or twice a year, so most trials change at most once between snapshots. Monthly would be 3x the manual link work. | If a record changed twice between snapshots, the event is dated to the *last* posting, which can be after the real news. Biases *against* a sharp day-0 reaction. |
| A-2 | Event = a completion date that was still in the future at the earlier snapshot moved by at least 3 months. | A future milestone moving is news. Stale past-dated "anticipated" dates being fixed is paperwork. Validated: such future dates carry the "Anticipated" label in 100% of 3 test years. | Neutral. Sensitivity: 6 and 12 months. |
| A-3 | Day 0 = `last_update_posted` (public), not `last_update_submitted` (private). | Tests whether the *registry* moves prices. The submission date is used in a separate test: a reaction at submission points to another channel (press release, 8-K). | — |
| A-4 | Same-firm, same-direction events within 5 days merged into one firm-event. | One firm often updates several trials at once; counting each would multiply one piece of news. | Conservative. |
| A-5 | "Big pharma" = sponsors in the hand-checked alias table; analysed separately as a placebo. | One trial is immaterial to a $200B company. | — |
| A-6 | Sponsor→ticker by exact match on distinctive name words against today's NASDAQ/NYSE/AMEX listings, plus an alias table with validity dates. Matches whose descriptive words differ ("Entera Health" vs "Entera Bio") are excluded from the main sample. | Precision over recall: a wrong match adds pure noise. A 40-name audit found 2 errors before this rule; both are now excluded. | Firms delisted, acquired or bankrupt before Dec 2026 are missing (survivorship). Failed biotechs are exactly the ones with bad news, so this biases *against* finding underperformance. A database with delisted firms (e.g. CRSP) would fix this; listed as future work. |
| A-7 | Biotech benchmark XBI. | Removes sector-wide moves (FDA policy, rates, risk appetite). | Robustness: SPY, FF5 + momentum. |
| A-8 | Attention proxy = average daily dollar volume over the prior 60 days. | Analyst coverage and institutional ownership need paid data. Dollar volume is a standard liquidity/attention proxy. | Noisier than coverage; biases cross-sectional tests toward zero. |
| A-9 | Cash runway (A3) not tested. | Needs historical balance sheets (SEC XBRL or Compustat). SEC was unreachable from the project's network, and paid databases are out of scope. | Out of scope; listed as future work. |
| A-10 | Pipeline breadth = active industry trials per sponsor in the earlier snapshot. | Proxy for how much one trial matters to the firm. | Undercounts firms that run trials under several sponsor names. |

## Study B: supply shocks

| # | Assumption | Why | Effect on results |
|---|---|---|---|
| B-1 | Recalls (Class I/II, FDA enforcement reports) added as a second trigger. | The openFDA shortage list holds only current shortages; resolved ones are mostly gone (61 of 1,614 records). Recalls give a full, dated history since 2012. | Increases power; event dates are exact. |
| B-2 | Recall day 0 = enforcement report date. | That is when FDA publishes it. Firms sometimes announce earlier, so the [-5, -1] window is reported. | If firms pre-announce, day-0 effects shrink (bias against). |
| B-3 | Competitor = a listed holder of an approved, currently marketed Rx application (Drugs@FDA) for the same molecule and route, approved before the event. | The application holder is the manufacturer of record. Repackagers and distributors are excluded. | Drugs@FDA marketing status is *current*; a firm that exited before the event may still be counted. Adds noise (bias toward zero). |
| B-4 | Molecule = drug name with salt and dosage-form words removed. | "Bupivacaine HCl injection" and "bupivacaine" are the same market. | Merges extended- and immediate-release versions, which can be separate markets. Bias toward zero. |
| B-5 | Each stock benchmarked to its home index (NIFTY 50, FTSE 100, DAX, SMI, CSI 300, S&P 500 via SPY). | Many generics makers trade outside the US. | — |
| B-6 | Labeling/packaging recalls are a placebo. | They rarely interrupt supply, so competitors shouldn't gain. | — |
| B-7 | Materiality proxied by firm type (specialist vs diversified) and crowding (<= 3 listed rivals). | Drug-level revenue by firm is not public. | Coarse proxies bias B2 toward zero. |
| B-8 | Price channel (B3) uses NADAC, which covers retail-pharmacy drugs only. | It is the only free, weekly, national price series by product. Most hospital injectables are not covered. | B3 is tested on oral/retail shortages only (79 events). |
| B-9 | Prices from Yahoo Finance (via `yfinance`), downloaded slowly on the author's machine for non-commercial research. | Free and reproducible; paid databases are out of scope. | Missing delisted firms (as A-6). |
