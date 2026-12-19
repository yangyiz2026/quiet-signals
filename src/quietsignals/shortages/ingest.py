"""Download the FDA drug shortage database through openFDA.

Each record is one *package* (an NDC) from one company that FDA lists
for a shortage of a given generic drug. A shortage of "cisplatin" will
therefore have several rows: one per affected or available product, from
each company. That structure is exactly what Study B needs: within one
shortage, some companies are short and others are still supplying.
"""
from __future__ import annotations

import pandas as pd

from ..common.http import ROOT, cached_json

URL = "https://api.fda.gov/drug/shortages.json"
OUT = ROOT / "data" / "interim" / "shortages.parquet"


def fetch_all(page: int = 1000) -> list[dict]:
    first = cached_json(URL, {"limit": 1, "skip": 0}, subdir="openfda_shortages")
    total = first["meta"]["results"]["total"]
    rows: list[dict] = []
    for skip in range(0, total, page):
        rows += cached_json(URL, {"limit": page, "skip": skip}, subdir="openfda_shortages")["results"]
    return rows


def to_frame(rows: list[dict]) -> pd.DataFrame:
    recs = []
    for r in rows:
        of = r.get("openfda", {}) or {}
        recs.append({
            "generic_name": r.get("generic_name"),
            "company_name": r.get("company_name"),
            "package_ndc": r.get("package_ndc"),
            "status": r.get("status"),
            "availability": r.get("availability"),
            "update_type": r.get("update_type"),
            "shortage_reason": r.get("shortage_reason"),
            "related_info": r.get("related_info"),
            "initial_posting_date": pd.to_datetime(r.get("initial_posting_date"), format="%m/%d/%Y", errors="coerce"),
            "update_date": pd.to_datetime(r.get("update_date"), format="%m/%d/%Y", errors="coerce"),
            "discontinued_date": pd.to_datetime(r.get("discontinued_date"), format="%m/%d/%Y", errors="coerce"),
            "dosage_form": r.get("dosage_form"),
            "therapeutic_category": "; ".join(r.get("therapeutic_category") or []),
            "substance_name": "; ".join(of.get("substance_name") or []),
            "manufacturer_name": "; ".join(of.get("manufacturer_name") or []),
            "application_number": "; ".join(of.get("application_number") or []),
            "route": "; ".join(of.get("route") or []),
        })
    return pd.DataFrame(recs)


def main() -> pd.DataFrame:
    df = to_frame(fetch_all())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    print(f"saved {len(df)} rows -> {OUT}")
    return df


if __name__ == "__main__":
    main()
