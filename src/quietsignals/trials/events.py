"""Detect primary-completion-date changes between consecutive snapshots.

For each pair of consecutive snapshots (S_prev, S_next) and each
industry-sponsored interventional trial present in both:

    changed  = the anticipated primary completion date (PCD) moved
    reposted = last_update_posted moved forward between the snapshots

An event needs both. Its public date is `last_update_posted` in S_next:
that is when ClinicalTrials.gov published the new record.

Known imprecision (documented in the README): if a record was updated
more than once between snapshots, the posting date is the *last* update,
which can be later than the update that actually moved the date. That
biases toward finding a delayed or diluted reaction, i.e. against a sharp
day-0 effect. We report how often the gap between snapshots exceeds
typical update intervals.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..common.http import ROOT

SNAP = ROOT / "data" / "interim" / "aact_snapshots"
OUT = ROOT / "data" / "processed" / "trial_events.parquet"
COLS = ["nct_id", "last_update_posted", "last_update_submitted", "primary_completion_date", "primary_completion_type",
        "completion_date", "overall_status", "phase", "study_type", "enrollment", "enrollment_type",
        "lead_class", "lead_sponsor", "brief_title", "why_stopped", "number_of_facilities", "start_date"]


def load(path: Path) -> pd.DataFrame:
    d = pd.read_parquet(path, columns=COLS + ["snapshot_date"])
    d = d[(d.lead_class.str.upper() == "INDUSTRY") & (d.study_type.str.upper().str.startswith("INTERVENTIONAL"))]
    d["overall_status"] = d.overall_status.str.upper().str.replace(" ", "_").str.replace(",", "")
    d["primary_completion_type"] = d.primary_completion_type.astype("string").str.upper()
    return d


def phase_bucket(p: pd.Series) -> pd.Series:
    s = p.fillna("").str.upper().str.replace(" ", "")
    out = pd.Series("Other/NA", index=p.index)
    out[s.str.contains("PHASE1|EARLY_PHASE1|EARLYPHASE1")] = "Phase 1"
    out[s.str.contains("PHASE2")] = "Phase 2"
    out[s.str.contains("PHASE3")] = "Phase 3"
    out[s.str.contains("PHASE4")] = "Phase 4"
    return out


def detect() -> pd.DataFrame:
    paths = sorted(SNAP.glob("*.parquet"))
    events, prev = [], None
    for p in paths:
        cur = load(p)
        if prev is not None:
            m = prev.merge(cur, on="nct_id", suffixes=("_0", "_1"))
            m = m[m.primary_completion_date_0.notna() & m.primary_completion_date_1.notna()]
            # The old date must still have been in the future at the earlier snapshot:
            # a real forward-looking milestone. (Validated: such dates are labelled
            # "Anticipated" in 100% of cases; see README, "Event definition".)
            m = m[m.primary_completion_date_0 > m.snapshot_date_0]
            m = m[m.last_update_posted_1 > m.last_update_posted_0]
            m = m[m.last_update_posted_1 > m.snapshot_date_0]
            shift = (m.primary_completion_date_1 - m.primary_completion_date_0).dt.days
            m = m.assign(shift_days=shift)
            m = m[m.shift_days != 0]
            # An "Actual" date replacing an anticipated one that slipped is still a slip,
            # but a trial that completed *early* and reports an Actual date is also kept
            # (as an acceleration). Status changes are recorded for analysis.
            m["event_date"] = m.last_update_posted_1
            m["snap_prev"], m["snap_next"] = m.snapshot_date_0, m.snapshot_date_1
            events.append(m)
        prev = cur
        print(p.stem, len(cur))
    ev = pd.concat(events, ignore_index=True)
    ev["shift_months"] = ev.shift_days / 30.44
    ev["phase_b"] = phase_bucket(ev.phase_1)
    # Remaining time to the old anticipated date when the change was posted
    ev["months_to_old_pcd"] = (ev.primary_completion_date_0 - ev.event_date).dt.days / 30.44
    ev["enroll_shortfall"] = np.where(
        (ev.enrollment_type_1.str.upper() == "ACTUAL") & (ev.enrollment_type_0.str.upper().isin(["ANTICIPATED", "ESTIMATED"])) & (ev.enrollment_0 > 0),
        ev.enrollment_1 / ev.enrollment_0, np.nan)
    ev["terminated_or_suspended"] = ev.overall_status_1.isin(["TERMINATED", "SUSPENDED", "WITHDRAWN"])
    ev["became_actual"] = ev.primary_completion_type_1 == "ACTUAL"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    ev.to_parquet(OUT, index=False)
    return ev


if __name__ == "__main__":
    ev = detect()
    print(len(ev), "date-change events")
    print((ev.shift_days > 0).mean(), "share delays")
