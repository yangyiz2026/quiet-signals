"""Abnormal returns for one event.

An abnormal return is the part of a stock's return that a benchmark model
does not explain. We fit the model on an estimation window that ends well
before the event, so the event itself cannot leak into the fit.

Timeline (in trading days, relative to the event day 0):

    |---- estimation window ----|  gap  |---- event window ----|
   est_start               est_end       win_start         win_end
     (-250)                  (-31)         (-5)               (+60)

Supported models
----------------
- "market_adjusted": AR = r - r_benchmark            (no estimation needed)
- "market_model":    AR = r - (alpha + beta * r_benchmark)
- "factor":          AR = r - (alpha + b' f)  with any factor columns,
                     e.g. Fama-French 3 or 5 factors (excess returns).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Windows:
    est_start: int = -250
    est_end: int = -31
    win_start: int = -5
    win_end: int = 60
    min_est_obs: int = 120  # skip events with too little pre-event history

    def __post_init__(self) -> None:
        if not (self.est_start < self.est_end < self.win_start <= 0 <= self.win_end):
            raise ValueError("windows must satisfy est_start < est_end < win_start <= 0 <= win_end")


@dataclass
class EventResult:
    """Abnormal returns for one event, indexed by relative day."""
    event_id: str
    ar: pd.Series                      # abnormal returns, index = relative day
    sigma: float                       # residual std. dev. in the estimation window
    n_est: int                         # estimation observations used
    params: dict = field(default_factory=dict)

    def car(self, start: int, end: int) -> float:
        return float(self.ar.loc[start:end].sum())

    def bhar(self, start: int, end: int, normal: pd.Series | None = None) -> float:
        """Buy-and-hold abnormal return. Needs the normal (expected) returns."""
        if normal is None:
            raise ValueError("BHAR needs the expected-return series")
        raw = self.ar.loc[start:end] + normal.loc[start:end]
        return float(np.prod(1 + raw) - np.prod(1 + normal.loc[start:end]))


def _relative_index(dates: pd.DatetimeIndex, event_date: pd.Timestamp) -> pd.Series:
    """Map trading dates to relative trading-day numbers.

    Day 0 is the first trading day on or after the event date. This matters:
    if a record is posted on a Saturday, the market can only react on Monday.
    """
    pos = dates.searchsorted(event_date, side="left")
    if pos >= len(dates):
        raise ValueError("event date is after the last available price")
    return pd.Series(np.arange(len(dates)) - pos, index=dates)


def abnormal_returns(
    event_id: str,
    event_date: pd.Timestamp,
    stock: pd.Series,
    benchmark: pd.DataFrame,
    model: str = "market_model",
    windows: Windows | None = None,
    rf: pd.Series | None = None,
) -> EventResult | None:
    """Compute abnormal returns for one event.

    Parameters
    ----------
    stock : daily simple returns of the stock, DatetimeIndex.
    benchmark : DataFrame of daily regressors. For market models use one
        column (e.g. XBI or the market). For "factor", pass all factors.
    rf : optional risk-free rate; if given, stock returns are converted to
        excess returns (use this with Fama-French factors).

    Returns None when there is not enough data, so callers can record
    *why* an event was dropped instead of failing.
    """
    w = windows or Windows()
    df = pd.concat({"r": stock}, axis=1).join(benchmark, how="inner").dropna()
    if rf is not None:
        df["r"] = df["r"] - rf.reindex(df.index).fillna(0.0)
    if df.empty:
        return None

    try:
        rel = _relative_index(df.index, pd.Timestamp(event_date))
    except ValueError:
        return None
    df["rel"] = rel.values

    est = df[(df.rel >= w.est_start) & (df.rel <= w.est_end)]
    win = df[(df.rel >= w.win_start) & (df.rel <= w.win_end)]
    if len(win) < (w.win_end - w.win_start + 1) * 0.8:
        return None

    xcols = list(benchmark.columns)
    if model == "market_adjusted":
        resid_est = est["r"] - est[xcols[0]]
        ar = win["r"] - win[xcols[0]]
        params = {}
        n_est = len(est)
    else:
        if model == "market_model":
            xcols = xcols[:1]
        if len(est) < w.min_est_obs:
            return None
        X = np.column_stack([np.ones(len(est)), est[xcols].to_numpy()])
        coef, *_ = np.linalg.lstsq(X, est["r"].to_numpy(), rcond=None)
        resid_est = est["r"] - X @ coef
        Xw = np.column_stack([np.ones(len(win)), win[xcols].to_numpy()])
        ar = win["r"] - Xw @ coef
        params = {"alpha": coef[0], **{f"b_{c}": b for c, b in zip(xcols, coef[1:])}}
        n_est = len(est)

    dof = max(n_est - (len(params) if params else 0), 1)
    sigma = float(np.sqrt(np.sum(np.square(resid_est)) / dof)) if n_est else np.nan
    ar.index = win["rel"].to_numpy()
    return EventResult(event_id=event_id, ar=ar.astype(float), sigma=sigma, n_est=n_est, params=params)
