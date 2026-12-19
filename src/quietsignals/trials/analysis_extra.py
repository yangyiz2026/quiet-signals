"""Study A follow-ups decided AFTER seeing the first results (see amendment log).

1. Survivor-matched benchmark. Our price data only covers firms still listed in
   Dec 2026, so any portfolio of them has positive hindsight alpha. We compare
   each event portfolio to an equal-weighted portfolio of the same survivor
   universe (all small/mid tickers in the sample, held whenever they trade).
   Both sides share the survivorship, so it cancels in the difference.
2. Outlier-robust tests. Small-cap biotech returns have a lottery tail (rare
   +200% buyouts). We add a sign test (share of negative CARs) and medians
   (Mann-Whitney) next to the means.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from ..common.http import ROOT
from ..common.prices import returns_wide
from ..eventstudy import build_portfolio

PROC, TAB = ROOT / "data" / "processed", ROOT / "results" / "tables"


def nw_mean(x: pd.Series, lags: int = 10) -> tuple[float, float, float]:
    x = x.dropna()
    fit = sm.OLS(x.values, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(fit.params[0]), float(fit.tvalues[0]), float(fit.pvalues[0])


def survivor_matched():
    ev = pd.read_parquet(PROC / "firm_events.parquet")
    ev = ev[(ev.event_date >= "2016-06-01") & (ev.score >= 100)]
    R = returns_wide()
    small = sorted(set(ev[~ev.big_pharma].ticker) & set(R.columns))
    universe = R[small].mean(axis=1, skipna=True)  # equal-weight survivors
    rows = []
    ports = {}
    for lab, sub in [("delay", ev[(ev.type == "delay") & ~ev.big_pharma]), ("accel", ev[(ev.type == "accel") & ~ev.big_pharma])]:
        for hold in [(2, 20), (2, 60)]:
            p = build_portfolio(sub, R, hold_start=hold[0], hold_end=hold[1], min_names=5)["ret"]
            ports[(lab, hold)] = p
            diff = (p - universe.reindex(p.index)).dropna()
            m, t, pv = nw_mean(diff)
            rows.append({"portfolio": f"{lab} minus survivor universe", "hold": str(hold), "mean_daily": m,
                         "annualized": m * 252, "t_NW": t, "p": pv, "days": len(diff)})
    for hold in [(2, 20), (2, 60)]:
        d = (ports[("delay", hold)] - ports[("accel", hold)]).dropna()
        m, t, pv = nw_mean(d)
        rows.append({"portfolio": "delay minus accel (long-short)", "hold": str(hold), "mean_daily": m,
                     "annualized": m * 252, "t_NW": t, "p": pv, "days": len(d)})
    out = pd.DataFrame(rows)
    out.to_csv(TAB / "A_portfolio_survivor_matched.csv", index=False)
    return out


def robust_tests():
    d = pd.read_parquet(PROC / "A_event_level.parquet")  # delays, small/mid, CAR [2,60]
    rows = []
    n, k = d.car.notna().sum(), (d.car < 0).sum()
    rows.append({"test": "sign test: share of delay CARs [2,60] < 0", "N": n, "value": k / n,
                 "p": stats.binomtest(int(k), int(n), 0.5).pvalue})
    rows.append({"test": "median delay CAR [2,60] (Wilcoxon signed-rank)", "N": n, "value": d.car.median(),
                 "p": stats.wilcoxon(d.car.dropna()).pvalue})
    q1, q3 = d.adv.quantile([1 / 3, 2 / 3])
    lo, hi = d.car[d.adv <= q1].dropna(), d.car[d.adv >= q3].dropna()
    rows.append({"test": "A5 medians: low-volume tercile", "N": len(lo), "value": lo.median(), "p": np.nan})
    rows.append({"test": "A5 medians: high-volume tercile", "N": len(hi), "value": hi.median(), "p": np.nan})
    rows.append({"test": "A5 Mann-Whitney low vs high", "N": len(lo) + len(hi), "value": lo.median() - hi.median(),
                 "p": stats.mannwhitneyu(lo, hi).pvalue})
    rows.append({"test": "A5 share > +50% in 60 days: low vs high", "N": len(lo) + len(hi),
                 "value": f"{(lo > .5).mean():.3f} vs {(hi > .5).mean():.3f}", "p": np.nan})
    for nm, a, b in [("A4 concentration <=5 vs >5", d.n_active <= 5, d.n_active > 5),
                     ("A6 Phase 3 vs Phase 1", d.phase == "Phase 3", d.phase == "Phase 1")]:
        x, y = d.car[a].dropna(), d.car[b].dropna()
        rows.append({"test": f"{nm} (medians)", "N": len(x) + len(y), "value": f"{x.median():.4f} vs {y.median():.4f}",
                     "p": stats.mannwhitneyu(x, y).pvalue})
    out = pd.DataFrame(rows)
    out.to_csv(TAB / "A_robust_tests.csv", index=False)
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    print(survivor_matched().round(4).to_string())
    print(robust_tests().to_string())


def accel_event_level() -> pd.DataFrame:
    from ..eventstudy import abnormal_returns
    from ..common.prices import avg_dollar_volume
    ev = pd.read_parquet(PROC / "firm_events.parquet")
    ev = ev[(ev.event_date >= "2016-06-01") & (ev.score >= 100) & (ev.type == "accel") & ~ev.big_pharma]
    R = returns_wide()
    rows = []
    for e in ev.itertuples():
        if e.ticker not in R.columns:
            continue
        r = abnormal_returns(e.event_id, e.event_date, R[e.ticker].dropna(), R[["XBI"]].dropna())
        if r is not None:
            rows.append({"event_id": e.event_id, "ticker": e.ticker, "event_date": e.event_date, "car": r.car(2, 60),
                         "adv": avg_dollar_volume(e.ticker, e.event_date)})
    return pd.DataFrame(rows)


def matched_placebo(draws: int = 3, seed: int = 11, kind: str = "delay"):
    """Same tickers, random dates at least 60 trading days from any real event
    of that ticker. Identical method, so skew, survivorship and alpha
    estimation are held fixed; the gap is attributable to the delay."""
    from ..eventstudy import abnormal_returns
    from ..common.prices import avg_dollar_volume
    rng = np.random.default_rng(seed)
    ev = pd.read_parquet(PROC / "firm_events.parquet")
    ev = ev[(ev.event_date >= "2016-06-01") & (ev.score >= 100)]
    R = returns_wide()
    real = pd.read_parquet(PROC / "A_event_level.parquet") if kind == "delay" else accel_event_level()
    dates = R.index[(R.index >= "2016-06-01") & (R.index <= "2026-09-15")]
    busy = {t: g.event_date.values for t, g in ev.groupby("ticker")}
    rows = []
    for e in real.itertuples():
        evd = busy.get(e.ticker, np.array([], dtype="datetime64[ns]"))
        ok = np.ones(len(dates), bool)
        for x in evd:
            ok &= np.abs((dates.values - x).astype("timedelta64[D]").astype(int)) > 90
        s = R[e.ticker].dropna()
        ok &= (dates >= s.index.min() + pd.Timedelta(days=380)) & (dates <= s.index.max() - pd.Timedelta(days=95))
        cand = dates[ok]
        if len(cand) == 0:
            continue
        for d in rng.choice(cand, size=min(draws, len(cand)), replace=False):
            r = abnormal_returns("p", pd.Timestamp(d), s, R[["XBI"]].dropna())
            if r is not None:
                rows.append({"event_id": e.event_id, "ticker": e.ticker, "car": r.car(2, 60), "car01": r.car(0, 1),
                             "adv": avg_dollar_volume(e.ticker, pd.Timestamp(d))})
    pl = pd.DataFrame(rows)
    pl.to_parquet(PROC / f"A_placebo_random_{kind}.parquet", index=False)
    # real CAR[0,1] for comparison
    res = []
    for lab, x, y in [("CAR [2,60]", real.car, pl.car)]:
        res.append({"test": f"{kind} vs matched random dates, mean {lab}", "event": x.mean(), "placebo": y.mean(),
                    "diff": x.mean() - y.mean(), "p": stats.ttest_ind(x.dropna(), y.dropna(), equal_var=False).pvalue})
        res.append({"test": f"{kind} vs matched random dates, median {lab}", "event": x.median(), "placebo": y.median(),
                    "diff": x.median() - y.median(), "p": stats.mannwhitneyu(x.dropna(), y.dropna()).pvalue})
        res.append({"test": f"{kind} vs matched random dates, share negative {lab}", "event": (x < 0).mean(),
                    "placebo": (y < 0).mean(), "diff": (x < 0).mean() - (y < 0).mean(),
                    "p": stats.chi2_contingency([[(x < 0).sum(), (x >= 0).sum()], [(y < 0).sum(), (y >= 0).sum()]])[1]})
        lo_x, lo_y = x.clip(x.quantile(.01), x.quantile(.99)), y.clip(y.quantile(.01), y.quantile(.99))
        res.append({"test": f"{kind} vs matched random dates, winsorized mean {lab}", "event": lo_x.mean(), "placebo": lo_y.mean(),
                    "diff": lo_x.mean() - lo_y.mean(), "p": stats.ttest_ind(lo_x.dropna(), lo_y.dropna(), equal_var=False).pvalue})
    # by attention tercile (cutoffs from the real events)
    q1, q3 = real.adv.quantile([1 / 3, 2 / 3])
    for nm, f in [("low volume", lambda a: a <= q1), ("high volume", lambda a: a >= q3)]:
        x, y = real.car[f(real.adv)].dropna(), pl.car[f(pl.adv)].dropna()
        res.append({"test": f"A5 {nm}: {kind} vs placebo median", "event": x.median(), "placebo": y.median(),
                    "diff": x.median() - y.median(), "p": stats.mannwhitneyu(x, y).pvalue})
    out = pd.DataFrame(res)
    out.to_csv(TAB / f"A_matched_placebo_{kind}.csv", index=False)
    return out, len(pl)
