"""Build Study B events: who is hit by a supply shock, and who competes.

Two triggers
------------
1. Shortages (openFDA drug shortage list). Event date = the drug's first
   posting date. Affected firms: companies listed for that drug as
   unavailable or limited. Competitors: other listed holders of an approved,
   currently marketed application for the same molecule and route.
2. Recalls (FDA enforcement reports, 2012+). Event date = the enforcement
   report date (when FDA publishes it). Affected firm: the recalling firm.
   Competitors: as above.

Identity
--------
Firms are identified through data/manual/manufacturer_parents.csv: a regex
on the firm name maps it to a listed parent and ticker, with dates when
that mapping is valid (mergers, spin-offs, IPOs). Distributors and
repackagers (Cardinal, McKesson) are never counted as competitors.

Molecule matching
-----------------
Drug names are reduced to a base molecule by dropping salt and form words
("CISPLATIN" from "Cisplatin Injection"; "BUPIVACAINE" from "Bupivacaine
Hydrochloride"). Combination products keep all molecules, sorted.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from ..common.http import ROOT

INTERIM = ROOT / "data" / "interim"
PROC = ROOT / "data" / "processed"
PARENTS = ROOT / "data" / "manual" / "manufacturer_parents.csv"
NOT_COMPETITORS = {"CAH", "MCK"}

SALTS = r"\b(hydrochloride|hcl|hydrobromide|sodium|potassium|calcium|magnesium|sulfate|sulphate|phosphate|acetate|citrate|tartrate|bitartrate|maleate|mesylate|besylate|fumarate|succinate|lactate|gluconate|chloride|bromide|dihydrate|monohydrate|trihydrate|anhydrous|disodium|dipropionate|propionate|valerate|hyclate|tromethamine|meglumine|in|and|usp|liposomal|liposome|dimesylate|dimesilate|saccharate|aspartate|monohydrochloride|dihydrochloride|nitrate|oxide|sulfonate|benzoate|pamoate|decanoate)\b"
FORMS = r"\b(injection|injectable|tablets?|capsules?|solution|suspension|oral|for|extended|release|delayed|er|xr|sr|dr|ir|odt|cream|ointment|gel|patch|powder|lyophilized|vials?|ampules?|syringes?|prefilled|premixed|single|dose|multi|bag|kit|emulsion|concentrate|sterile|ophthalmic|topical|intravenous|iv|im|subcutaneous|chewable|film|coated|orally|disintegrating|elixir|syrup|drops|spray|nasal|inhalation|aerosol|mg|ml|mcg|percent|units?|\d+(\.\d+)?%?)\b"
ROUTE_MAP = {"INJECT": "injectable", "INTRAVENOUS": "injectable", "INTRAMUSCULAR": "injectable", "SUBCUTANEOUS": "injectable",
             "ORAL": "oral", "TABLET": "oral", "CAPSULE": "oral", "TOPICAL": "topical", "OPHTHALMIC": "ophthalmic",
             "INHALATION": "inhalation", "NASAL": "nasal"}


def molecule_key(name: str | None) -> str | None:
    if not name or not isinstance(name, str):
        return None
    parts = re.split(r";|,| and |/", name.lower())
    mols = set()
    for p in parts:
        p = re.sub(r"\([^)]*\)", " ", p)
        p = re.sub(SALTS, " ", p)
        p = re.sub(FORMS, " ", p)
        p = re.sub(r"[^a-z\s-]", " ", p)
        p = re.sub(r"\s+", " ", p).strip()
        if len(p) >= 4:
            mols.add(p)
    return "; ".join(sorted(mols)) if mols else None


def route_family(*texts) -> str | None:
    t = " ".join(str(x) for x in texts if isinstance(x, str)).upper()
    for k, v in ROUTE_MAP.items():
        if k in t:
            return v
    return None


class ParentMap:
    def __init__(self):
        p = pd.read_csv(PARENTS, dtype=str).fillna("")
        p["rx"] = p.pattern.apply(lambda s: re.compile(s, re.I))
        self.p = p

    def lookup(self, firm: str, date: pd.Timestamp) -> dict | None:
        if not isinstance(firm, str):
            return None
        for r in self.p.itertuples():
            if r.rx.search(firm):
                if r.valid_from and date < pd.Timestamp(r.valid_from):
                    continue
                if r.valid_to and date > pd.Timestamp(r.valid_to):
                    continue
                if not r.ticker:
                    return None
                return {"parent": r.parent, "ticker": r.ticker, "benchmark": r.benchmark}
        return None


def holders_table() -> pd.DataFrame:
    """Approved, currently marketed Rx products from Drugs@FDA with keys."""
    d = pd.read_parquet(INTERIM / "drugsfda.parquet")
    d = d[d.marketing_status == "Prescription"].copy()
    d["mol"] = d.ingredients.map(molecule_key)
    d["route_f"] = [route_family(r, f) for r, f in zip(d.route, d.dosage_form)]
    return d.dropna(subset=["mol"])


def competitors(holders: pd.DataFrame, pm: ParentMap, mol: str, route: str | None, date, exclude: set[str]) -> list[dict]:
    h = holders[holders.mol == mol]
    if route:
        h = h[(h.route_f == route) | h.route_f.isna()]
    # an application approved after the event can't have been a competitor then
    h = h[(h.approval_date.isna()) | (h.approval_date <= date)]
    out, seen = [], set()
    for firm in h.sponsor_name.unique():
        m = pm.lookup(firm, date)
        if m and m["ticker"] not in exclude and m["ticker"] not in NOT_COMPETITORS and m["ticker"] not in seen:
            seen.add(m["ticker"])
            out.append({**m, "firm": firm})
    return out


def shortage_events(holders, pm) -> pd.DataFrame:
    s = pd.read_parquet(INTERIM / "shortages.parquet")
    s["mol"] = [molecule_key(a) or molecule_key(b) for a, b in zip(s.substance_name, s.generic_name)]
    s["route_f"] = [route_family(a, b, c) for a, b, c in zip(s.route, s.dosage_form, s.generic_name)]
    rows = []
    for (mol, route), g in s.dropna(subset=["mol"]).groupby(["mol", "route_f"], dropna=False):
        date = g.initial_posting_date.min()
        if pd.isna(date):
            continue
        short = g[g.availability.fillna("").str.contains("Unavailable|Limited", case=False)]
        affected = {}
        for firm in short.company_name.unique():
            m = pm.lookup(firm, date)
            if m:
                affected[m["ticker"]] = m
        listed_available = set()
        for firm in g[g.availability.fillna("").str.startswith("Available")].company_name.unique():
            m = pm.lookup(firm, date)
            if m:
                listed_available.add(m["ticker"])
        comps = competitors(holders, pm, mol, route if isinstance(route, str) else None, date, set(affected))
        reason = "; ".join(sorted(set(g.shortage_reason.dropna())))
        base = {"trigger": "shortage", "event_key": f"S|{mol}|{route}", "molecule": mol, "route": route,
                "event_date": date, "reason": reason, "n_companies_listed": g.company_name.nunique(),
                "n_competitors": len(comps), "n_affected": len(affected)}
        for t, m in affected.items():
            rows.append({**base, "role": "affected", "ticker": t, "parent": m["parent"], "benchmark": m["benchmark"]})
        for c in comps:
            rows.append({**base, "role": "competitor", "ticker": c["ticker"], "parent": c["parent"],
                         "benchmark": c["benchmark"], "also_on_shortage_list_available": c["ticker"] in listed_available})
    return pd.DataFrame(rows)


def recall_reason_class(reason: str) -> str:
    r = (reason or "").lower()
    if re.search(r"steril|microbial|contaminat|particulate|endotoxin|fungal|bacteri|mold", r):
        return "sterility/contamination"
    if re.search(r"cgmp|good manufacturing|gmp", r):
        return "cGMP"
    if re.search(r"subpotent|superpotent|impurit|dissolution|degradat|stability|out of specification|oos|nitrosamine|ndma", r):
        return "quality/potency"
    if re.search(r"label|mislabel|packag|lot number|expir", r):
        return "labeling/packaging"
    return "other"


def recall_events(holders, pm) -> pd.DataFrame:
    r = pd.read_parquet(INTERIM / "recalls.parquet")
    r = r[r.product_type.eq("Drugs") & r.classification.isin(["Class I", "Class II"])]
    r = r[r.report_date >= "2015-06-01"]
    vocab = sorted(holders.mol.unique(), key=len, reverse=True)
    vocab_single = [v for v in vocab if ";" not in v]

    def find_mol(gen, desc):
        k = molecule_key(gen) if gen else None
        if k and k in set(holders.mol):
            return k
        d = " " + re.sub(r"[^a-z\s]", " ", (desc or "").lower()) + " "
        hits = [v for v in vocab_single if f" {v} " in d]
        if not hits:
            return None
        hits = sorted(set(hits))
        key = "; ".join(hits)
        return key if key in set(holders.mol) else hits[0]

    rows = []
    for eid, g in r.groupby("event_id"):
        date = g.report_date.min()
        firm = g.recalling_firm.iloc[0]
        m = pm.lookup(firm, date)
        if not m or m["ticker"] in NOT_COMPETITORS:
            continue
        cls = "Class I" if (g.classification == "Class I").any() else "Class II"
        reason = g.reason_for_recall.iloc[0]
        mols = set()
        for gen, desc in zip(g.of_generic, g.product_description):
            k = find_mol(gen, desc)
            if k:
                mols.add((k, route_family(desc)))
        base = {"trigger": "recall", "recall_event_id": eid, "event_date": date, "classification": cls,
                "reason_class": recall_reason_class(reason), "recalling_parent": m["parent"],
                "n_products": len(g), "nationwide": g.distribution_pattern.fillna("").str.contains("nationwide", case=False).any()}
        rows.append({**base, "event_key": f"R|{eid}", "role": "affected", "ticker": m["ticker"], "parent": m["parent"],
                     "benchmark": m["benchmark"], "molecule": "; ".join(sorted(k for k, _ in mols))})
        for mol, route in mols:
            for c in competitors(holders, pm, mol, route, date, {m["ticker"]}):
                rows.append({**base, "event_key": f"R|{eid}|{mol}", "role": "competitor", "ticker": c["ticker"],
                             "parent": c["parent"], "benchmark": c["benchmark"], "molecule": mol, "route": route})
    return pd.DataFrame(rows)


def main():
    holders, pm = holders_table(), ParentMap()
    s = shortage_events(holders, pm)
    r = recall_events(holders, pm)
    ev = pd.concat([s, r], ignore_index=True)
    PROC.mkdir(parents=True, exist_ok=True)
    ev.to_parquet(PROC / "supply_events.parquet", index=False)
    for trig, g in ev.groupby("trigger"):
        print(trig, g.groupby("role").size().to_dict(), "events:", g.event_key.nunique(),
              "tickers:", g.ticker.nunique(), "years:", g.event_date.dt.year.min(), "-", g.event_date.dt.year.max())
    return ev


if __name__ == "__main__":
    main()
