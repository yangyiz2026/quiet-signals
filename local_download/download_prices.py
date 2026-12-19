"""Download daily stock prices for the tickers in tickers.txt.

Run on your own computer:
    pip install yfinance pandas
    python download_prices.py

What it does: asks Yahoo Finance for public daily prices, one ticker at a
time, with a pause between requests, and appends them to prices.csv in this
folder. Nothing else: it reads tickers.txt and writes prices.csv and
failed.txt, and does not touch any other file.

Polite by design: about one request every 2 seconds. If Yahoo signals "too
many requests", the script stops at once and keeps what it has. Run it again
later and it continues where it left off (finished tickers are skipped).

Data source: Yahoo Finance via the yfinance library, used for personal,
non-commercial research.
"""
import csv
import os
import sys
import time

import yfinance as yf

HERE = os.path.dirname(os.path.abspath(__file__))
TICKERS = os.path.join(HERE, "tickers.txt")
OUT = os.path.join(HERE, "prices.csv")
FAILED = os.path.join(HERE, "failed.txt")
START = "2015-06-01"
PAUSE = 2.0


def done_tickers():
    if not os.path.exists(OUT):
        return set()
    with open(OUT) as f:
        return {row["ticker"] for row in csv.DictReader(f)}


def main():
    tickers = [t.strip() for t in open(TICKERS) if t.strip()]
    done = done_tickers()
    todo = [t for t in tickers if t not in done]
    print(f"{len(tickers)} tickers, {len(done)} already done, {len(todo)} to go (~{len(todo) * PAUSE / 60:.0f} min)")
    new_file = not os.path.exists(OUT)
    with open(OUT, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["ticker", "date", "adj_close", "close", "volume"])
        for i, t in enumerate(todo, 1):
            try:
                df = yf.Ticker(t).history(start=START, auto_adjust=False, actions=False)
            except Exception as e:  # noqa: BLE001
                msg = str(e)
                if "Too Many Requests" in msg or "Rate limit" in msg or "429" in msg:
                    print(f"\nYahoo asked us to slow down. Stopping politely after {i - 1} tickers.")
                    print("Run the script again in an hour or so; it will continue where it stopped.")
                    sys.exit(0)
                open(FAILED, "a").write(f"{t}\t{msg[:100]}\n")
                df = None
            if df is not None and len(df):
                for d, r in df.iterrows():
                    w.writerow([t, d.strftime("%Y-%m-%d"), f"{r['Adj Close']:.6f}", f"{r['Close']:.6f}", int(r["Volume"] or 0)])
                f.flush()
            elif df is not None:
                open(FAILED, "a").write(f"{t}\tno data\n")
            if i % 25 == 0:
                print(f"  {i}/{len(todo)} done")
            time.sleep(PAUSE)
    print("Finished. Share this folder (prices.csv) with Claude.")


if __name__ == "__main__":
    main()
