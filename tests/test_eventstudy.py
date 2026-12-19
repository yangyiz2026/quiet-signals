"""Tests on synthetic data where we know the true answer.

1. Plant a -5% abnormal return on day 0: the engine must find about -5%.
2. Plant nothing: tests should reject at about their nominal 5% rate.
3. No look-ahead: changing returns after the window must not change results.
"""
import numpy as np
import pandas as pd
import pytest

from quietsignals.eventstudy import (Windows, abnormal_returns, build_portfolio,
                                     factor_alpha, holm, mean_car_path, window_test)

DATES = pd.bdate_range("2015-01-01", "2020-12-31")


def simulate(n_events=200, effect=0.0, effect_days=(0,), seed=1, beta=1.2, vol=0.03):
    rng = np.random.default_rng(seed)
    mkt = pd.Series(rng.normal(0.0004, 0.012, len(DATES)), index=DATES, name="mkt")
    events, rets = [], {}
    for i in range(n_events):
        r = 0.0002 + beta * mkt.to_numpy() + rng.normal(0, vol, len(DATES))
        pos = rng.integers(300, len(DATES) - 100)
        for d in effect_days:
            r[pos + d] += effect / len(effect_days)
        tkr = f"T{i}"
        rets[tkr] = pd.Series(r, index=DATES)
        events.append({"event_id": f"E{i}", "ticker": tkr, "event_date": DATES[pos]})
    return mkt, pd.DataFrame(rets), pd.DataFrame(events)


def run(mkt, rets, events, model="market_model"):
    out = []
    for e in events.itertuples():
        res = abnormal_returns(e.event_id, e.event_date, rets[e.ticker], mkt.to_frame(), model=model)
        if res is not None:
            out.append(res)
    return out


def test_recovers_planted_effect():
    mkt, rets, ev = simulate(effect=-0.05)
    res = run(mkt, rets, ev)
    t = window_test(res, 0, 0)
    assert t.mean_car == pytest.approx(-0.05, abs=0.006)
    assert t.p_bmp < 0.001 and t.p_boot < 0.001


def test_market_model_estimates_beta():
    mkt, rets, ev = simulate(n_events=50, beta=1.5)
    res = run(mkt, rets, ev)
    betas = [r.params["b_mkt"] for r in res]
    assert np.mean(betas) == pytest.approx(1.5, abs=0.05)


def test_size_under_null():
    rejections = 0
    for s in range(40):
        mkt, rets, ev = simulate(n_events=60, seed=100 + s)
        t = window_test(run(mkt, rets, ev), 0, 5, n_boot=500)
        rejections += t.p_bmp < 0.05
    assert rejections / 40 < 0.15  # nominal 5%; loose bound for 40 trials


def test_drift_shape():
    """Effect spread over days 1..20 should show as a slowly falling path."""
    mkt, rets, ev = simulate(effect=-0.10, effect_days=tuple(range(1, 21)))
    path = mean_car_path(run(mkt, rets, ev), -5, 40)
    assert abs(path.loc[0, "mean_car"]) < 0.01
    assert path.loc[20, "mean_car"] == pytest.approx(-0.10, abs=0.015)


def test_no_lookahead():
    mkt, rets, ev = simulate(n_events=5)
    e = ev.iloc[0]
    a = abnormal_returns("x", e.event_date, rets[e.ticker], mkt.to_frame(), windows=Windows(win_end=10))
    r2 = rets[e.ticker].copy()
    pos = DATES.searchsorted(e.event_date)
    r2.iloc[pos + 11:] += 1.0  # wild changes after the window
    b = abnormal_returns("x", e.event_date, r2, mkt.to_frame(), windows=Windows(win_end=10))
    pd.testing.assert_series_equal(a.ar, b.ar)


def test_weekend_event_maps_to_monday():
    mkt, rets, _ = simulate(n_events=1)
    sat = pd.Timestamp("2018-06-02")
    res = abnormal_returns("x", sat, rets["T0"], mkt.to_frame())
    monday = pd.Timestamp("2018-06-04")
    assert res is not None
    assert rets["T0"].index.searchsorted(sat) == rets["T0"].index.get_loc(monday)


def test_calendar_portfolio_alpha():
    mkt, rets, ev = simulate(n_events=300, effect=-0.06, effect_days=tuple(range(1, 31)))
    port = build_portfolio(ev, rets, hold_start=1, hold_end=30, min_names=3)
    fit = factor_alpha(port["ret"], mkt.to_frame())
    assert fit["alpha_daily"] == pytest.approx(-0.002, abs=0.0008)
    assert fit["p_alpha"] < 0.01


def test_holm_monotone():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == pytest.approx(0.03)
    assert adj["c"] == pytest.approx(0.06)
    assert adj["b"] == pytest.approx(0.06)
