# Quiet Signals: Do Markets Read Government Databases?

**Theme:** External Information and Market Behavior

Public regulatory databases update without press releases. Do stock prices
react when they change, or does the information sit unnoticed?

- **Study A:** Do delays to expected clinical-trial completion dates on
  ClinicalTrials.gov predict biotech stock underperformance?
- **Study B:** When FDA posts a drug shortage, do competing producers of
  the same drug outperform?

> Status: work in progress. Results are not filled in yet.
> Hypotheses were pre-registered in [HYPOTHESES.md](HYPOTHESES.md)
> before any returns were computed.

## Repository layout
```
HYPOTHESES.md                 pre-registered hypotheses and amendment log
src/quietsignals/eventstudy/  shared engine: abnormal returns, tests, portfolios
src/quietsignals/trials/      Study A pipeline (AACT snapshots)
src/quietsignals/shortages/   Study B pipeline (openFDA, CMS prices)
src/quietsignals/common/      cached, polite HTTP
data/manual/                  hand-built mappings, each with notes
tests/                        engine tests on synthetic data with known answers
results/                      generated figures and tables
paper/                        write-up
```

## Reproduce
```bash
pip install -e ".[dev]"
export QS_USER_AGENT="Your Name your.email@umich.edu"   # required by SEC
pytest                                                   # engine tests
python -m quietsignals.shortages.ingest                  # Study B raw data
```

## Methods (summary)
- Market-model abnormal returns, estimation window [-250, -31].
- Event day 0 is the first trading day on or after the information became
  public.
- BMP and bootstrap tests for event-level results; calendar-time portfolio
  alpha with Newey-West errors to handle event clustering.
- Holm correction across cross-sectional splits.

## Data sources
| Source | Used for |
|--------|----------|
| AACT (CTTI) archived snapshots of ClinicalTrials.gov | trial date histories |
| openFDA drug shortages | shortage events, affected vs. available firms |
| SEC EDGAR | sponsor→ticker mapping, cash and burn rate (XBRL) |
| CMS NADAC / Medicaid utilization | drug price response |
| Yahoo Finance (or CRSP) | stock returns |
| Kenneth French Data Library | factor returns |
