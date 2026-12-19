"""Download FDA recall enforcement reports and the NDC product directory.

Recalls give Study B a second, much longer event history (2012 onward).
A recall is a dated supply shock to one manufacturer, so it is a direct
proxy for "a manufacturer experiences a shortage".

openFDA limits: skip <= 25,000 and, without an API key, about 1,000
requests per day. The NDC directory (139k products) is larger than the
skip limit, so we split it into slices with `count` queries and download
each slice separately.
"""
from __future__ import annotations

import pandas as pd

from ..common.http import ROOT, cached_json

BASE = "https://api.fda.gov/drug"
INTERIM = ROOT / "data" / "interim"


def _page(endpoint: str, search: str | None, total: int, sub: str) -> list[dict]:
    rows = []
    for skip in range(0, total, 1000):
        p = {"limit": 1000, "skip": skip}
        if search:
            p["search"] = search
        rows += cached_json(f"{BASE}/{endpoint}.json", p, subdir=sub)["results"]
    return rows


def fetch_recalls() -> pd.DataFrame:
    meta = cached_json(f"{BASE}/enforcement.json", {"limit": 1}, subdir="openfda_enforcement")
    rows = _page("enforcement", None, meta["meta"]["results"]["total"], "openfda_enforcement")
    df = pd.DataFrame(rows)
    for c in ["recall_initiation_date", "report_date", "center_classification_date", "termination_date"]:
        df[c] = pd.to_datetime(df[c], format="%Y%m%d", errors="coerce")
    df["of_generic"] = df["openfda"].apply(lambda o: "; ".join((o or {}).get("generic_name", [])))
    df["of_ndc"] = df["openfda"].apply(lambda o: "; ".join((o or {}).get("product_ndc", [])))
    df = df.drop(columns=["openfda"])
    df.to_parquet(INTERIM / "recalls.parquet", index=False)
    return df


def fetch_ndc() -> pd.DataFrame:
    """Download prescription products of the NDC directory.

    We keep only categories that matter for prescription supply (ANDA, NDA,
    BLA, authorized generics, unapproved Rx). ANDA has more rows than the
    25k skip limit, so it is split into marketing-start-date ranges.
    """
    keep = ["ANDA", "NDA", "BLA", "NDA AUTHORIZED GENERIC", "UNAPPROVED DRUG OTHER",
            "UNAPPROVED DRUG FOR USE IN DRUG SHORTAGE"]
    ranges = [("19000101", "20091231"), ("20100101", "20161231"), ("20170101", "20201231"),
              ("20210101", "20231231"), ("20240101", "20301231")]
    rows: list[dict] = []
    for term in keep:
        base = f'marketing_category:"{term}"'
        slices = [base] if term != "ANDA" else [f"{base} AND marketing_start_date:[{a} TO {b}]" for a, b in ranges]
        for s in slices:
            n = cached_json(f"{BASE}/ndc.json", {"search": s, "limit": 1}, subdir="openfda_ndc")["meta"]["results"]["total"]
            if n > 25000:
                raise RuntimeError(f"slice too big: {s} ({n})")
            rows += _page("ndc", s, n, "openfda_ndc")
    recs = []
    for r in rows:
        recs.append({
            "product_ndc": r.get("product_ndc"),
            "labeler_code": (r.get("product_ndc") or "").split("-")[0],
            "labeler_name": r.get("labeler_name"),
            "generic_name": r.get("generic_name"),
            "brand_name": r.get("brand_name"),
            "dosage_form": r.get("dosage_form"),
            "route": "; ".join(r.get("route") or []),
            "marketing_category": r.get("marketing_category"),
            "application_number": r.get("application_number"),
            "marketing_start_date": pd.to_datetime(r.get("marketing_start_date"), format="%Y%m%d", errors="coerce"),
            "ingredients": "; ".join(a.get("name", "") for a in (r.get("active_ingredients") or [])),
            "manufacturer_name": "; ".join((r.get("openfda") or {}).get("manufacturer_name", [])),
        })
    df = pd.DataFrame(recs).drop_duplicates("product_ndc")
    df.to_parquet(INTERIM / "ndc.parquet", index=False)
    return df


if __name__ == "__main__":
    INTERIM.mkdir(parents=True, exist_ok=True)
    r = fetch_recalls(); print("recalls", len(r))
    n = fetch_ndc(); print("ndc products", len(n))


def fetch_drugsfda() -> pd.DataFrame:
    """Drugs@FDA: who holds each application (the actual manufacturer of
    record), with each product's ingredients, form, route and status.
    One row per product."""
    rows: list[dict] = []
    for pre in ["ANDA", "NDA", "BLA"]:
        s = f"application_number:{pre}*"
        n = cached_json(f"{BASE}/drugsfda.json", {"search": s, "limit": 1}, subdir="openfda_drugsfda")["meta"]["results"]["total"]
        rows += _page("drugsfda", s, n, "openfda_drugsfda")
    recs = []
    for a in rows:
        subs = a.get("submissions") or []
        orig = [s.get("submission_status_date") for s in subs if s.get("submission_type") == "ORIG" and s.get("submission_status") == "AP"]
        for p in a.get("products") or []:
            recs.append({
                "application_number": a.get("application_number"),
                "sponsor_name": a.get("sponsor_name"),
                "approval_date": pd.to_datetime(min(orig), format="%Y%m%d", errors="coerce") if orig else pd.NaT,
                "ingredients": "; ".join(sorted(i.get("name", "") for i in p.get("active_ingredients") or [])),
                "dosage_form": p.get("dosage_form"),
                "route": p.get("route"),
                "marketing_status": p.get("marketing_status"),
                "brand_name": p.get("brand_name"),
                "te_code": p.get("te_code"),
            })
    df = pd.DataFrame(recs)
    df.to_parquet(INTERIM / "drugsfda.parquet", index=False)
    return df
