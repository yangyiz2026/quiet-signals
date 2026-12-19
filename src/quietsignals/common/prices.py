"""Load daily prices and turn them into clean daily returns.

Input: data/raw/prices/prices.csv with columns ticker, date, adj_close,
close, volume (written by local_download/download_prices.py). Any file with
the same columns (for example from CRSP) can replace it without touching the
analysis.

Cleaning rules (each one is a stated assumption):
- Returns come from adjusted closes (dividends and splits included).
- A daily return above +300% or below -95% is treated as a data error and
  set to missing, unless the price stays at the new level for the next 5
  days (then it is real, e.g. an acquisition or trial readout).
- Days with no trade (volume 0 and unchanged price) count as missing, so
  illiquid stocks don't show fake zero returns.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from .http import ROOT

import os
from pathlib import Path

PRICES = Path(os.environ.get("QS_PRICES", ROOT / "data" / "raw" / "prices" / "prices.csv"))


@lru_cache(maxsize=1)
def load_long() -> pd.DataFrame:
    df = pd.read_csv(PRICES, parse_dates=["date"])
    df = df.dropna(subset=["adj_close"]).sort_values(["ticker", "date"])
    df = df[df.adj_close > 0]
    return df


@lru_cache(maxsize=1)
def returns_wide() -> pd.DataFrame:
    df = load_long()
    px = df.pivot_table(index="date", columns="ticker", values="adj_close")
    vol = df.pivot_table(index="date", columns="ticker", values="volume")
    r = px.pct_change(fill_method=None)
    stale = (vol == 0) & (r == 0)
    r = r.mask(stale)
    # implausible jumps that immediately reverse are data errors
    fwd = px.shift(-5) / px - 1
    bad = ((r > 3.0) | (r < -0.95)) & (fwd.abs() > 0.5)
    r = r.mask(bad)
    return r


@lru_cache(maxsize=1)
def dollar_volume() -> pd.DataFrame:
    df = load_long()
    df = df.assign(dv=df.close * df.volume)
    return df.pivot_table(index="date", columns="ticker", values="dv")


def avg_dollar_volume(ticker: str, before: pd.Timestamp, days: int = 60) -> float:
    dv = dollar_volume()
    if ticker not in dv.columns:
        return np.nan
    s = dv[ticker].loc[:before - pd.Timedelta(days=1)].tail(days)
    return float(s.mean()) if len(s) >= days // 2 else np.nan
