"""Map ClinicalTrials.gov lead-sponsor names to listed tickers, offline.

Two layers, no web requests:

1. A hand-checked alias table (data/manual/sponsor_aliases.csv) for big
   pharma, their subsidiaries, and acquisitions, with validity dates. If a
   sponsor matches an alias pattern, the alias decides, even when it says
   "no ticker" (private) or the event falls outside the valid dates.
2. A strict name match against the list of companies currently listed on
   NASDAQ, NYSE and NYSE American (public snapshot of NASDAQ's screener,
   github.com/rreichel3/US-Stock-Symbols). Accepted only when the names
   are near-identical (see `accept`). Borderline candidates go to
   results/tables/sponsor_match_review.csv for audit.

Limitation (stated in the README): firms that were delisted, acquired or
went bankrupt before Dec 2026 are not in a current listing, so their
events drop out. That is survivorship bias, and it biases Study A
*against* finding underperformance. A database that keeps delisted firms
(such as CRSP) would remove it.

Precision matters more than recall: a false match adds pure noise to the
event study; a missed match only shrinks the sample.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz, process

from ..common.http import ROOT

ALIASES = ROOT / "data" / "manual" / "sponsor_aliases.csv"
LISTINGS = ROOT / "data" / "manual" / "us_listings.csv"
OUT = ROOT / "data" / "processed" / "sponsor_tickers.parquet"
REVIEW = ROOT / "results" / "tables" / "sponsor_match_review.csv"

LEGAL = r"\b(inc|incorporated|corp|corporation|co|company|llc|l l c|ltd|limited|plc|sa|s a|ag|gmbh|nv|n v|bv|b v|srl|s r l|spa|s p a|a/s|as|ab|asa|oy|oyj|kk|k k|se|sas|pty|holdings?|group|the|usa|us|u s|global|international|intl|american depositary shares?|ads|common stock|ordinary shares?|class [a-c]|shares?)\b"
GENERIC = r"\b(pharmaceuticals?|pharma|therapeutics|biosciences?|biotherapeutics|biotech(nology)?|biopharma(ceuticals)?|biologics|medical|medicine|sciences?|laboratories|labs?|oncology|research|development|r and d|clinical|healthcare|health|technologies|technology|bio|and)\b"


def norm(s: str) -> str:
    s = s.lower().replace("&", " and ")
    s = re.sub(r"[,.()'\-/]", " ", s)
    s = re.sub(LEGAL, " ", s)
    return re.sub(r"\s+", " ", s).strip()


def core(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(GENERIC, " ", norm(s))).strip()


def load_listings(repo: Path) -> pd.DataFrame:
    rows = []
    for exch in ["nasdaq", "nyse", "amex"]:
        for r in json.load(open(repo / exch / f"{exch}_full_tickers.json")):
            rows.append({"ticker": r["symbol"].strip().replace("/", "-"), "name": r["name"], "exchange": exch.upper(),
                         "industry": r.get("industry", ""), "sector": r.get("sector", ""), "country": r.get("country", "")})
    df = pd.DataFrame(rows)
    # keep primary common/ADS lines; drop warrants, rights, units, preferreds, notes
    bad = r"\b(warrants?|rights?|units?|preferred|notes? due|debentures?|depositary shares? each representing a 1/)"
    df = df[~df.name.str.lower().str.contains(bad)]
    df = df[~df.ticker.str.contains(r"[\^\.]")]
    df["n"], df["c"] = df.name.map(norm), df.name.map(core)
    LISTINGS.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(LISTINGS, index=False)
    return df


def generic_words(s: str) -> set[str]:
    return set(re.findall(GENERIC, norm(s))) - {"and"}


def accept(sp: str, cand: pd.Series) -> tuple[bool, float]:
    """Accept if the distinctive core words match exactly (core >= 5 letters,
    so 'Bio' alone can't match) or the full normalized names score >= 97.

    Score 100 = core match and the descriptive words agree (or one side has
    none): high confidence. Score 90 = core match but descriptive words
    differ ("Entera Health" vs "Entera Bio"): low confidence, excluded from
    the main sample and used only in a robustness check."""
    cs = core(sp)
    if cs and cs == cand.c and len(cs.replace(" ", "")) >= 5:
        g1 = {w[0] if isinstance(w, tuple) else w for w in generic_words(sp)}
        g2 = {w[0] if isinstance(w, tuple) else w for w in generic_words(cand["name"])}
        return True, (100.0 if (not g1 or not g2 or g1 & g2) else 90.0)
    r = fuzz.token_sort_ratio(norm(sp), cand.n)
    return r >= 97, r


def alias_rows(aliases: pd.DataFrame, sponsor: str) -> pd.DataFrame | None:
    s = sponsor.lower().strip()
    hit = aliases[aliases.sponsor_pattern.apply(lambda p: re.search(p, s) is not None)]
    return hit if len(hit) else None


def build(sponsors: list[str], listings: pd.DataFrame) -> pd.DataFrame:
    aliases = pd.read_csv(ALIASES, dtype=str).fillna("")
    by_core = listings.groupby("c")
    out, review = [], []
    names = listings.n.tolist()
    for sp in sponsors:
        a = alias_rows(aliases, sp)
        if a is not None:
            for r in a.itertuples():
                out.append({"lead_sponsor": sp, "ticker": r.ticker or None, "valid_from": r.valid_from or None,
                            "valid_to": r.valid_to or None, "method": "alias", "score": 100.0, "matched_name": r.note})
            continue
        cs = core(sp)
        cands = listings.loc[by_core.groups[cs]] if cs in by_core.groups else pd.DataFrame()
        best = None
        for _, c in cands.iterrows():
            ok, sc = accept(sp, c)
            if ok and (best is None or sc > best[1]):
                best = (c, sc)
        if best is None:
            for nm, sc, idx in process.extract(norm(sp), names, scorer=fuzz.token_sort_ratio, limit=3):
                c = listings.iloc[idx]
                ok, sc2 = accept(sp, c)
                if ok:
                    best = (c, sc2)
                    break
                if sc >= 85:
                    review.append({"lead_sponsor": sp, "candidate": c.ticker, "name": c["name"], "score": sc})
        if best is not None:
            c, sc = best
            out.append({"lead_sponsor": sp, "ticker": c.ticker, "valid_from": None, "valid_to": None,
                        "method": "name_match", "score": sc, "matched_name": c["name"]})
    df = pd.DataFrame(out)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    REVIEW.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(review).to_csv(REVIEW, index=False)
    return df


if __name__ == "__main__":
    import sys
    listings = load_listings(Path(sys.argv[1]))
    ev = pd.read_parquet(ROOT / "data" / "processed" / "trial_events.parquet", columns=["lead_sponsor_1"])
    sponsors = ev.lead_sponsor_1.dropna().value_counts().index.tolist()
    df = build(sponsors, listings)
    print(df.method.value_counts().to_dict(), "with ticker:", df.ticker.notna().sum(), "unique tickers:", df.ticker.nunique())
