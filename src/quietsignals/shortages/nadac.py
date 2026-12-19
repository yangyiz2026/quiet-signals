"""Price channel (hypothesis B3): do drug prices rise after a shortage?

Source: CMS NADAC (National Average Drug Acquisition Cost), the weekly
survey-based price pharmacies pay, per NDC. Queried through the
data.medicaid.gov datastore API, filtered to each shortage molecule and to
the years around its shortage, generics only.

Coverage limit (stated in the README): NADAC covers drugs dispensed by
retail pharmacies. Most hospital injectables (a large share of shortages)
are not in it. B3 is therefore tested on the oral and other retail drugs.

Design: for each (molecule, event), we build a monthly price index per NDC
relative to the last month before the posting date, then average log
changes by event month (-12 .. +12). Controls: the same calendar months for
a fixed set of generic molecules that never appear on the shortage list,
so general generic price deflation is netted out (difference-in-differences).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common.http import ROOT, cached_json

DATASETS = {  # data.medicaid.gov dataset ids, one per year
    2014: "ba0c3734-8012-549a-8f50-2ff389d0e0ef", 2015: "4d7af295-2132-55a8-b40c-d6630061f3e8",
    2016: "7656fc17-f1b4-566b-9a2d-c4a4f2ac7ae1", 2017: "1c5d0fc9-693a-534a-8240-4627d9362b0d",
    2018: "8de1b213-73c5-552b-b84e-ac795f34d056", 2019: "76a1984a-6d69-5e4d-86c8-65eb31f0506d",
    2020: "c933dc16-7de9-52b6-8971-4b75992673e0", 2021: "d5eaf378-dcef-5779-83de-acdd8347d68e",
    2022: "dfa2ab14-06c2-457a-9e36-5cb6d80f8d93", 2023: "4a00010a-132b-4e4d-a611-543c9521280f",
    2024: "99315a95-37ac-4eee-946a-3c523b4c481e", 2025: "f38d0706-1239-442c-a3cc-40ef1b686ac0",
    2026: "fbb83258-11c7-47f5-8b18-5f8e79f7e704",
}
# Common generics never on the FDA shortage list in our data: the control group.
CONTROLS = ["ATORVASTATIN", "LISINOPRIL", "AMLODIPINE", "LOSARTAN", "SERTRALINE", "GABAPENTIN", "MONTELUKAST", "PANTOPRAZOLE"]
OUT = ROOT / "data" / "processed"


def fetch(molecule: str, year: int) -> pd.DataFrame:
    if year not in DATASETS:
        return pd.DataFrame()
    u = f"https://data.medicaid.gov/api/1/datastore/query/{DATASETS[year]}/0"
    rows, offset = [], 0
    while True:
        p = {"conditions[0][property]": "ndc_description", "conditions[0][value]": f"{molecule.upper()}%",
             "conditions[0][operator]": "like",
             "conditions[1][property]": "classification_for_rate_setting", "conditions[1][value]": "G",
             "properties[0]": "ndc_description", "properties[1]": "ndc", "properties[2]": "nadac_per_unit",
             "properties[3]": "effective_date", "limit": 5000, "offset": offset}
        d = cached_json(u, p, subdir="nadac", min_interval=0.4)
        res = d.get("results", [])
        rows += res
        if len(res) < 5000:
            break
        offset += 5000
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["nadac_per_unit"] = pd.to_numeric(df.nadac_per_unit, errors="coerce")
    df["effective_date"] = pd.to_datetime(df.effective_date, errors="coerce")
    df["molecule"] = molecule.lower()
    return df


def monthly_index(df: pd.DataFrame, event: pd.Timestamp) -> pd.DataFrame:
    """Log price relative to the last pre-event month, per NDC, by event month."""
    d = df.dropna(subset=["nadac_per_unit", "effective_date"]).copy()
    d = d[d.nadac_per_unit > 0]
    d["m"] = (d.effective_date.dt.year - event.year) * 12 + (d.effective_date.dt.month - event.month)
    d = d[(d.m >= -12) & (d.m <= 12)]
    g = d.groupby(["ndc", "m"]).nadac_per_unit.median().reset_index()
    base = g[g.m == -1].set_index("ndc").nadac_per_unit
    g = g[g.ndc.isin(base.index)]
    g["dlog"] = np.log(g.nadac_per_unit) - np.log(g.ndc.map(base))
    return g


def build(events: pd.DataFrame) -> pd.DataFrame:
    """events: one row per shortage with columns molecule, event_date."""
    out = []
    ctrl_cache: dict[int, pd.DataFrame] = {}
    for e in events.itertuples():
        mol = e.molecule.split(";")[0].strip()
        y = e.event_date.year
        if y < 2015 or y > 2026:
            continue
        raw = pd.concat([fetch(mol, yy) for yy in (y - 1, y, y + 1)], ignore_index=True)
        if raw.empty:
            continue
        idx = monthly_index(raw, e.event_date)
        if idx.empty:
            continue
        idx["group"] = "shortage"
        idx["molecule"], idx["event_date"] = mol, e.event_date
        # controls over the same calendar window
        cidx = []
        for c in CONTROLS:
            craw = pd.concat([fetch(c, yy) for yy in (y - 1, y, y + 1)], ignore_index=True)
            if not craw.empty:
                ci = monthly_index(craw, e.event_date)
                ci["group"], ci["molecule"], ci["event_date"] = "control", c.lower(), e.event_date
                cidx.append(ci)
        out += [idx] + cidx
        print(mol, e.event_date.date(), "NDCs:", idx.ndc.nunique())
    res = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    res.to_parquet(OUT / "nadac_event_index.parquet", index=False)
    return res


def analyse() -> pd.DataFrame:
    """Difference-in-differences of log prices: shortage drugs vs controls.

    Unit = (molecule, event). For each unit we average the per-NDC log
    price change by event month. Effect = mean change in months +1..+6
    minus months -6..-2, shortage minus control (same calendar window).
    Standard errors: across shortage events (each event is one observation),
    so many NDCs of one drug don't inflate precision.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import stats

    d = pd.read_parquet(OUT / "nadac_event_index.parquet")
    d["unit"] = d.molecule + "|" + d.event_date.astype(str)
    by = d.groupby(["group", "event_date", "molecule", "m"]).dlog.mean().reset_index()
    ctrl = by[by.group == "control"].groupby(["event_date", "m"]).dlog.mean().rename("ctrl")
    sh = by[by.group == "shortage"].join(ctrl, on=["event_date", "m"])
    sh["diff"] = sh.dlog - sh.ctrl
    path = sh.groupby("m").agg(mean=("diff", "mean"), se=("diff", lambda x: x.std(ddof=1) / np.sqrt(x.notna().sum())), n=("diff", "count"),
                               shortage=("dlog", "mean"), control=("ctrl", "mean"))
    unit = sh.groupby(["event_date", "molecule"]).apply(
        lambda g: g.loc[g.m.between(1, 6), "diff"].mean() - g.loc[g.m.between(-6, -2), "diff"].mean(), include_groups=False).dropna()
    t, p = stats.ttest_1samp(unit, 0.0)
    summary = pd.DataFrame([{"test": "B3 price channel: post(+1..+6) - pre(-6..-2), shortage minus control, log points",
                             "N_events": len(unit), "mean": unit.mean(), "median": unit.median(), "t": t, "p": p,
                             "pct_effect": float(np.expm1(unit.mean()))}])
    tab = ROOT / "results" / "tables"
    tab.mkdir(parents=True, exist_ok=True)
    summary.to_csv(tab / "B3_price_channel.csv", index=False)
    path.to_csv(tab / "B3_price_path.csv")

    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.plot(path.index, path["mean"] * 100, color="#c4462b", lw=2, label="Shortage drugs minus controls")
    ax.fill_between(path.index, (path["mean"] - 1.96 * path.se) * 100, (path["mean"] + 1.96 * path.se) * 100, color="#c4462b", alpha=0.12, lw=0)
    ax.axhline(0, color="#8a94a6", lw=0.8)
    ax.axvline(0, color="#8a94a6", lw=0.8, ls="--")
    ax.set_xlabel("Months relative to FDA shortage posting")
    ax.set_ylabel("Log price change vs month -1 (×100)")
    ax.set_title(f"Generic drug prices around FDA shortage postings (N={len(unit)} shortages)", loc="left", fontsize=11, color="#1f2a44")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "B3_price_path.png", dpi=160)
    plt.close(fig)
    return summary
