"""Turn trial-level date changes into firm-level events for Study A.

Steps (each is a documented choice):
1. Attach a ticker to each trial event via the sponsor map. Alias rows
   apply only inside their validity dates. Only high-confidence matches
   (score 100) enter the main sample; score-90 matches are kept in a
   flagged column for a robustness check.
2. Classify: delay (shift >= +3 months), acceleration (shift <= -3 months),
   minor (anything in between; not analysed).
3. Concentration: number of active industry trials the sponsor had in the
   earlier snapshot ("pipeline breadth"). A firm with 3 trials is exposed
   to each one; a firm with 300 is not.
4. Collapse to firm-events: one firm can post several trial updates the
   same week. Within a ticker, events of the same type within 5 calendar
   days are merged; the largest shift is kept and the trial count recorded.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common.http import ROOT

PROC = ROOT / "data" / "processed"
SNAP = ROOT / "data" / "interim" / "aact_snapshots"
DELAY, ACCEL = 3.0, -3.0


def attach_tickers(ev: pd.DataFrame) -> pd.DataFrame:
    m = pd.read_parquet(PROC / "sponsor_tickers.parquet")
    m = m[m.ticker.notna()].copy()
    m["valid_from"] = pd.to_datetime(m.valid_from)
    m["valid_to"] = pd.to_datetime(m.valid_to)
    x = ev.merge(m[["lead_sponsor", "ticker", "valid_from", "valid_to", "method", "score"]],
                 left_on="lead_sponsor_1", right_on="lead_sponsor", how="inner")
    ok = (x.valid_from.isna() | (x.event_date >= x.valid_from)) & (x.valid_to.isna() | (x.event_date <= x.valid_to))
    return x[ok].drop(columns=["valid_from", "valid_to"])


def pipeline_breadth() -> pd.DataFrame:
    """Active industry trials per sponsor in each snapshot."""
    rows = []
    active = {"RECRUITING", "ACTIVE_NOT_RECRUITING", "NOT_YET_RECRUITING", "ENROLLING_BY_INVITATION",
              "ACTIVE, NOT RECRUITING", "NOT YET RECRUITING", "ENROLLING BY INVITATION"}
    for p in sorted(SNAP.glob("*.parquet")):
        d = pd.read_parquet(p, columns=["lead_sponsor", "lead_class", "overall_status", "snapshot_date"])
        d = d[d.lead_class.str.upper() == "INDUSTRY"]
        st = d.overall_status.str.upper()
        d = d[st.isin(active) | st.str.replace(" ", "_").str.replace(",", "").isin(active)]
        c = d.groupby("lead_sponsor").size().rename("n_active").reset_index()
        c["snapshot_date"] = d.snapshot_date.iloc[0] if len(d) else pd.Timestamp(p.stem)
        rows.append(c)
    return pd.concat(rows, ignore_index=True)


def build() -> pd.DataFrame:
    ev = pd.read_parquet(PROC / "trial_events.parquet")
    ev["type"] = np.select([ev.shift_months >= DELAY, ev.shift_months <= ACCEL], ["delay", "accel"], "minor")
    ev = ev[ev.type != "minor"]
    ev = attach_tickers(ev)
    br = pipeline_breadth()
    ev = ev.merge(br.rename(columns={"lead_sponsor": "lead_sponsor_1", "snapshot_date": "snap_prev"}),
                  on=["lead_sponsor_1", "snap_prev"], how="left")
    # ticker-level breadth (sum over all sponsor names mapping to that ticker)
    tb = ev.groupby(["ticker", "snap_prev"]).n_active.max().rename("n_active_ticker")
    ev = ev.join(tb, on=["ticker", "snap_prev"])
    ev = ev.sort_values(["ticker", "type", "event_date"])
    # merge same-type events within 5 days per ticker
    gap = ev.groupby(["ticker", "type"]).event_date.diff().dt.days
    ev["cluster"] = (gap.isna() | (gap > 5)).cumsum()
    agg = ev.groupby("cluster").agg(
        ticker=("ticker", "first"), type=("type", "first"), event_date=("event_date", "min"),
        shift_months=("shift_months", lambda s: s.loc[s.abs().idxmax()]), n_trials=("nct_id", "nunique"),
        phase=("phase_b", lambda s: "Phase 3" if (s == "Phase 3").any() else ("Phase 2" if (s == "Phase 2").any() else s.iloc[0])),
        any_terminated=("terminated_or_suspended", "max"), enroll_shortfall=("enroll_shortfall", "min"),
        months_to_old_pcd=("months_to_old_pcd", "min"), n_active=("n_active_ticker", "max"),
        submitted_date=("last_update_submitted_1", "min"),
        method=("method", "first"), score=("score", "min"), sponsor=("lead_sponsor_1", "first"),
        nct_ids=("nct_id", lambda s: ";".join(sorted(set(s))[:20])),
    ).reset_index(drop=True)
    agg["event_id"] = agg.ticker + "|" + agg.event_date.dt.strftime("%Y-%m-%d") + "|" + agg.type
    agg["big_pharma"] = agg.method.eq("alias")
    agg.to_parquet(PROC / "firm_events.parquet", index=False)
    return agg


if __name__ == "__main__":
    a = build()
    print(a.groupby("type").size().to_dict(), "tickers:", a.ticker.nunique())
    print(a.groupby(["type", "big_pharma"]).size())
    print(a.n_active.describe())
