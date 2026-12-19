"""Process a batch of pasted AACT signed links.

Reads links from a text file (or stdin), takes each snapshot's date from
the filename inside the link, fetches the needed tables in parallel
(links expire 5 minutes after issue), then normalizes each snapshot to a
compact parquet file and deletes the raw text files.

The AACT schema changed over the years (for example `last_changed_date`
in 2017 became `last_update_posted_date`). `normalize` maps both to one
set of column names.
"""
from __future__ import annotations

import re
import shutil
import sys
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from ..common.http import ROOT
from .snapshot_fetch import OUT as RAW_AACT, fetch

SNAP = ROOT / "data" / "interim" / "aact_snapshots"

STUDY_COLS = {
    "nct_id": ["nct_id"],
    "last_update_posted": ["last_update_posted_date", "last_changed_date"],
    "last_update_submitted": ["last_update_submitted_date"],
    "first_posted": ["study_first_posted_date", "first_received_date"],
    "start_date": ["start_date"],
    "primary_completion_date": ["primary_completion_date"],
    "primary_completion_type": ["primary_completion_date_type"],
    "completion_date": ["completion_date"],
    "completion_type": ["completion_date_type"],
    "overall_status": ["overall_status"],
    "phase": ["phase"],
    "study_type": ["study_type"],
    "enrollment": ["enrollment"],
    "enrollment_type": ["enrollment_type"],
    "why_stopped": ["why_stopped"],
    "brief_title": ["brief_title"],
    "source": ["source"],
}


def _date_from_url(url: str) -> str:
    q = urllib.parse.unquote(url)
    m = re.search(r"(20\d{2})(\d{2})(\d{2})_", q)
    if not m:
        raise ValueError(f"no snapshot date in link: {url[:80]}")
    return f"{m[1]}-{m[2]}-{m[3]}"


def normalize(date: str) -> Path:
    src = RAW_AACT / date
    st = pd.read_csv(src / "studies.txt", sep="|", dtype=str, quoting=3, on_bad_lines="skip", low_memory=False)
    out = pd.DataFrame()
    for new, cands in STUDY_COLS.items():
        col = next((c for c in cands if c in st.columns), None)
        out[new] = st[col] if col else pd.NA
    for c in ["last_update_posted", "last_update_submitted", "first_posted", "start_date",
              "primary_completion_date", "completion_date"]:
        out[c] = pd.to_datetime(out[c], errors="coerce")
    out["enrollment"] = pd.to_numeric(out["enrollment"], errors="coerce")

    sp = pd.read_csv(src / "sponsors.txt", sep="|", dtype=str, quoting=3, on_bad_lines="skip")
    lead = sp[sp.lead_or_collaborator.str.lower() == "lead"][["nct_id", "agency_class", "name"]]
    lead = lead.drop_duplicates("nct_id").rename(columns={"agency_class": "lead_class", "name": "lead_sponsor"})
    out = out.merge(lead, on="nct_id", how="left")
    colls = sp[sp.lead_or_collaborator.str.lower() != "lead"].groupby("nct_id")["name"].agg("; ".join)
    out["collaborators"] = out.nct_id.map(colls)

    cv = src / "calculated_values.txt"
    if cv.exists():
        c = pd.read_csv(cv, sep="|", dtype=str, quoting=3, on_bad_lines="skip", usecols=lambda x: x in {"nct_id", "number_of_facilities", "has_us_facility"})
        out = out.merge(c.drop_duplicates("nct_id"), on="nct_id", how="left")
    # rows broken by embedded line breaks have no valid NCT id: drop them
    out = out[out.nct_id.str.fullmatch(r"NCT\d{8}", na=False)].drop_duplicates("nct_id")
    # Newer AACT exports use upper case (ESTIMATED/ACTUAL); map all to one spelling.
    for c in ["primary_completion_type", "completion_type", "enrollment_type"]:
        v = out[c].astype("string").str.strip().str.upper().map({"ACTUAL": "Actual", "ANTICIPATED": "Anticipated", "ESTIMATED": "Anticipated"})
        out[c] = v
    out["snapshot_date"] = pd.Timestamp(date)

    SNAP.mkdir(parents=True, exist_ok=True)
    path = SNAP / f"{date}.parquet"
    out.to_parquet(path, index=False)
    shutil.rmtree(src)
    return path


def run(urls: list[str]) -> None:
    jobs = [(_date_from_url(u), u) for u in urls]
    with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
        futs = {d: ex.submit(fetch, d, u) for d, u in jobs}
        for d, f in futs.items():
            try:
                rep = f.result()
                print(d, "fetched", round(rep["bytes_downloaded"] / 1e6), "MB")
            except Exception as e:  # noqa: BLE001
                print(d, "FAILED:", str(e)[:200])
    for d, _ in jobs:
        if (RAW_AACT / d / "studies.txt").exists():
            p = normalize(d)
            print(d, "->", p.name, f"{p.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    text = Path(sys.argv[1]).read_text() if len(sys.argv) > 1 else sys.stdin.read()
    run(re.findall(r"https://ctti-aact\.nyc3\.digitaloceanspaces\.com/\S+", text))
