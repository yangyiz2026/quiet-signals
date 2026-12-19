# Rebuild everything from raw data. Each step caches its downloads under data/raw/.
PY = PYTHONPATH=src python3 -W ignore


.PHONY: report all test data-b events-a events-b prices study-a study-b clean-results

all: test events-a events-b study-a study-b report

report:
	$(PY) -m quietsignals.report
	$(PY) -c "from quietsignals.report import spread_test; print(spread_test())"

test:
	$(PY) -m pytest -q

# Study B raw data (openFDA, Drugs@FDA)
data-b:
	$(PY) -m quietsignals.shortages.ingest
	$(PY) -m quietsignals.shortages.fda_ingest
	$(PY) -c "from quietsignals.shortages.fda_ingest import fetch_drugsfda; fetch_drugsfda()"

# Study A: AACT snapshots must already be in data/interim/aact_snapshots/
# (see README, "Getting the AACT snapshots").
events-a:
	$(PY) -m quietsignals.trials.events
	$(PY) -m quietsignals.trials.sponsor_map external/US-Stock-Symbols
	$(PY) -m quietsignals.trials.firm_events

events-b:
	$(PY) -m quietsignals.shortages.events

# Prices: run local_download/download_prices.py on your own machine, then copy
# prices.csv to data/raw/prices/prices.csv (see README, "Prices").
study-a:
	$(PY) -m quietsignals.trials.analysis
	$(PY) -m quietsignals.trials.analysis_extra
	$(PY) -c "from quietsignals.trials.analysis_extra import matched_placebo as m; m(kind='delay'); m(kind='accel')"

study-b:
	$(PY) -m quietsignals.shortages.analysis
	$(PY) -c "from quietsignals.shortages.nadac import analyse; print(analyse())"

clean-results:
	rm -f results/tables/*.csv results/figures/*.png
