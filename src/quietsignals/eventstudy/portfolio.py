"""Calendar-time portfolios.

Why: event-study t-tests assume events are independent. They are not.
Biotech stocks move together, and registry updates cluster in time. A
calendar-time portfolio fixes this. On each day we hold every stock that
had an event in the last k days, equal-weighted. We then regress that
portfolio's daily return on risk factors. The intercept (alpha) is the
average abnormal return per day, and its standard error automatically
accounts for cross-event correlation.

It is also a tradable strategy, which makes the result easier to judge:
"would this have made money after costs?"
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm


def build_portfolio(
    events: pd.DataFrame,
    returns: pd.DataFrame,
    hold_start: int = 1,
    hold_end: int = 60,
    min_names: int = 1,
) -> pd.DataFrame:
    """Daily equal-weighted return of stocks within their holding window.

    events : columns ['ticker', 'event_date']
    returns : wide DataFrame, index = trading dates, columns = tickers.
    hold_start=1 means we only buy the day *after* the event becomes public,
    so the strategy never trades on information it could not have had.
    """
    dates = returns.index
    weights = pd.DataFrame(0.0, index=dates, columns=returns.columns)
    for tkr, d in events[["ticker", "event_date"]].itertuples(index=False):
        if tkr not in returns.columns:
            continue
        pos = dates.searchsorted(pd.Timestamp(d), side="left")
        a, b = pos + hold_start, pos + hold_end
        if a >= len(dates):
            continue
        weights.iloc[a: min(b, len(dates) - 1) + 1, weights.columns.get_loc(tkr)] += 1.0
    n = (weights > 0).sum(axis=1)
    w = weights.div(weights.sum(axis=1).replace(0, np.nan), axis=0)
    port = (w * returns.fillna(0.0)).sum(axis=1)
    out = pd.DataFrame({"ret": port, "n_names": n})
    return out[out.n_names >= min_names]


def factor_alpha(port_ret: pd.Series, factors: pd.DataFrame, rf: pd.Series | None = None, lags: int = 5) -> dict:
    """Regress portfolio returns on factors; Newey-West standard errors."""
    y = port_ret.copy()
    if rf is not None:
        y = y - rf.reindex(y.index).fillna(0.0)
    df = pd.concat({"y": y}, axis=1).join(factors, how="inner").dropna()
    X = sm.add_constant(df[factors.columns])
    fit = sm.OLS(df["y"], X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {
        "alpha_daily": float(fit.params["const"]),
        "alpha_annual": float(fit.params["const"] * 252),
        "t_alpha": float(fit.tvalues["const"]),
        "p_alpha": float(fit.pvalues["const"]),
        "n_days": int(fit.nobs),
        "betas": {k: float(v) for k, v in fit.params.items() if k != "const"},
        "r2": float(fit.rsquared),
    }
