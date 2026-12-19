"""Study B: when a manufacturer has a supply shock, do competitors gain?

Each stock is benchmarked to its home market index (market model), because
many generics makers trade outside the US (India, UK, Germany, Switzerland,
China). FDA posts during US hours, so for Asian listings the first possible
reaction is the next local trading day; the [0, +1] window covers that.

Outputs (results/):
- tables/B_main.csv           B1, B4, B5 by window
- tables/B_cross_section.csv  B2 materiality, B6 severity, Holm-adjusted
- tables/B_placebo.csv        labeling recalls, random dates
- tables/B_portfolio.csv      calendar-time alpha for competitor portfolios
- figures/B_car_paths.png
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from ..common.http import ROOT
from ..common.prices import returns_wide
from ..eventstudy import Windows, abnormal_returns, build_portfolio, factor_alpha, holm, mean_car_path, window_test

PROC = ROOT / "data" / "processed"
TAB = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures"
WINDOWS = [(-5, -1), (0, 1), (0, 5), (2, 20), (0, 20), (0, 60)]
# Specialist generics/injectables makers, for whom one molecule can matter.
SPECIALISTS = {"AMRX", "ANIP", "AMPH", "HIK.L", "GLAND.NS", "EGRX", "CAPLIPOINT.NS", "UNICHEMLAB.NS", "AJANTPHARM.NS",
               "GRANULES.NS", "STAR.NS", "ALKEM.NS", "APLLTD.NS", "GLENMARK.NS", "TORNTPHARM.NS", "JUBLPHARMA.NS",
               "AUROPHARMA.NS", "ZYDUSLIFE.NS", "LUPIN.NS", "CIPLA.NS", "RDY", "SDZ.SW", "600521.SS", "TEVA", "VTRS"}
DIVERSIFIED = {"PFE", "NVS", "MRK", "SNY", "GSK", "AZN", "LLY", "ABBV", "JNJ", "BMY", "AMGN", "TAK", "BAX", "FRE.DE", "DSNKY", "BHC"}


def dedupe(ev: pd.DataFrame, days: int = 5) -> pd.DataFrame:
    """One firm-event per (ticker, role, trigger) within `days`; keep features of the first."""
    ev = ev.sort_values(["trigger", "role", "ticker", "event_date"]).copy()
    gap = ev.groupby(["trigger", "role", "ticker"]).event_date.diff().dt.days
    ev["cl"] = (gap.isna() | (gap > days)).cumsum()
    agg = {c: "first" for c in ev.columns if c not in ("cl",)}
    agg["n_competitors"] = "min" if "n_competitors" in ev.columns else "first"
    out = ev.groupby("cl").agg(agg).reset_index(drop=True)
    out["n_merged"] = ev.groupby("cl").size().values
    out["event_id"] = out.trigger + "|" + out.role + "|" + out.ticker + "|" + out.event_date.dt.strftime("%Y-%m-%d")
    return out


def compute(ev: pd.DataFrame) -> list:
    R = returns_wide()
    out = []
    for e in ev.itertuples():
        b = e.benchmark if e.benchmark in R.columns else "SPY"
        if e.ticker not in R.columns or b not in R.columns:
            continue
        r = abnormal_returns(e.event_id, e.event_date, R[e.ticker].dropna(), R[[b]].dropna(), windows=Windows(win_end=60))
        if r is not None:
            out.append(r)
    return out


def tab(res, label, windows=WINDOWS) -> pd.DataFrame:
    rows = []
    for a, b in windows:
        if len(res) >= 10:
            rows.append({"sample": label, **window_test(res, a, b).as_row()})
    return pd.DataFrame(rows)


def split_test(d: pd.DataFrame, name: str, a: pd.Series, b: pd.Series) -> dict:
    x, y = d.car[a.fillna(False)].dropna(), d.car[b.fillna(False)].dropna()
    if len(x) < 10 or len(y) < 10:
        return {"split": name, "N_a": len(x), "N_b": len(y)}
    t, p = stats.ttest_ind(x, y, equal_var=False)
    return {"split": name, "N_a": len(x), "mean_a": x.mean(), "N_b": len(y), "mean_b": y.mean(), "diff": x.mean() - y.mean(), "t": t, "p": p}


def random_dates(ev: pd.DataFrame, seed=7) -> pd.DataFrame:
    """Placebo: same firms, random dates drawn from the same years."""
    rng = np.random.default_rng(seed)
    d = ev.copy()
    span = pd.bdate_range("2016-06-01", "2026-09-30")
    d["event_date"] = rng.choice(span, size=len(d))
    d["event_id"] = "placebo|" + d.ticker + "|" + pd.to_datetime(d.event_date).dt.strftime("%Y-%m-%d") + "|" + np.arange(len(d)).astype(str)
    return d


def plot(paths, path, title):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    cols = ["#c4462b", "#2b7bc4", "#5b8c5a", "#8a94a6"]
    for (lab, p), c in zip(paths.items(), cols):
        ax.plot(p.index, p.mean_car * 100, color=c, lw=2, label=f"{lab} (N={int(p.n.max())})")
        ax.fill_between(p.index, p.lo * 100, p.hi * 100, color=c, alpha=0.12, lw=0)
    ax.axhline(0, color="#8a94a6", lw=0.8)
    ax.axvline(0, color="#8a94a6", lw=0.8, ls="--")
    ax.set_xlabel("Trading days relative to FDA posting (day 0)")
    ax.set_ylabel("Mean cumulative abnormal return (%)")
    ax.set_title(title, loc="left", fontsize=11, color="#1f2a44")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    raw = pd.read_parquet(PROC / "supply_events.parquet")
    raw = raw[raw.event_date >= "2016-06-01"]
    # number of listed rivals for each event (crowding, B2)
    ncomp = raw[raw.role == "competitor"].groupby("event_key").ticker.nunique()
    raw["n_competitors"] = raw.event_key.map(ncomp).fillna(0)
    ev = dedupe(raw)
    groups = {
        "Shortage: competitors (B1)": ev[(ev.trigger == "shortage") & (ev.role == "competitor")],
        "Shortage: affected firms (B4)": ev[(ev.trigger == "shortage") & (ev.role == "affected")],
        "Recall: competitors (B5)": ev[(ev.trigger == "recall") & (ev.role == "competitor") & (ev.reason_class != "labeling/packaging")],
        "Recall: recalling firm (B5)": ev[(ev.trigger == "recall") & (ev.role == "affected") & (ev.reason_class != "labeling/packaging")],
    }
    res, tabs = {}, []
    for lab, sub in groups.items():
        res[lab] = compute(sub)
        tabs.append(tab(res[lab], lab))
        print(lab, len(sub), "->", len(res[lab]))
    pd.concat(tabs, ignore_index=True).to_csv(TAB / "B_main.csv", index=False)
    plot({"Recall: competitors": mean_car_path(res["Recall: competitors (B5)"], -10, 60),
          "Recall: recalling firm": mean_car_path(res["Recall: recalling firm (B5)"], -10, 60),
          "Shortage: competitors": mean_car_path(res["Shortage: competitors (B1)"], -10, 60)}
         | ({"Shortage: affected": mean_car_path(res["Shortage: affected firms (B4)"], -10, 60)} if len(res["Shortage: affected firms (B4)"]) >= 10 else {}),
         FIG / "B_car_paths.png", "Stock reaction to FDA supply shocks")

    # cross-sections (B2, B6)
    rows = []
    for lab, window in [("Recall: competitors (B5)", (0, 20)), ("Shortage: competitors (B1)", (0, 60))]:
        car = pd.Series({r.event_id: r.car(*window) for r in res[lab]}, name="car")
        d = groups[lab].set_index("event_id").join(car, how="inner")
        rows.append(split_test(d, f"{lab} B2 specialist vs diversified {window}", d.ticker.isin(SPECIALISTS), d.ticker.isin(DIVERSIFIED)))
        rows.append(split_test(d, f"{lab} B2 <=3 listed rivals vs >3 {window}", d.n_competitors <= 3, d.n_competitors > 3))
        if "classification" in d and lab.startswith("Recall"):
            rows.append(split_test(d, f"{lab} B6 Class I vs Class II {window}", d.classification == "Class I", d.classification == "Class II"))
            rows.append(split_test(d, f"{lab} B6 sterility/cGMP vs quality/other {window}",
                                   d.reason_class.isin(["sterility/contamination", "cGMP"]), d.reason_class.isin(["quality/potency", "other"])))
            rows.append(split_test(d, f"{lab} nationwide vs not {window}", d.nationwide.astype(bool), ~d.nationwide.astype(bool)))
    for lab, window in [("Recall: recalling firm (B5)", (0, 20))]:
        car = pd.Series({r.event_id: r.car(*window) for r in res[lab]}, name="car")
        d = groups[lab].set_index("event_id").join(car, how="inner")
        rows.append(split_test(d, f"{lab} B6 Class I vs Class II {window}", d.classification == "Class I", d.classification == "Class II"))
        rows.append(split_test(d, f"{lab} specialist vs diversified {window}", d.ticker.isin(SPECIALISTS), d.ticker.isin(DIVERSIFIED)))
    cs = pd.DataFrame(rows)
    ok = cs.p.notna() if "p" in cs else pd.Series(False, index=cs.index)
    cs["p_holm"] = cs.split.map(holm(dict(zip(cs.split[ok], cs.p[ok])))) if ok.any() else np.nan
    cs.to_csv(TAB / "B_cross_section.csv", index=False)

    # placebos
    pl = []
    lab_rec = ev[(ev.trigger == "recall") & (ev.reason_class == "labeling/packaging")]
    pl.append(tab(compute(lab_rec[lab_rec.role == "competitor"]), "Labeling recalls: competitors", [(0, 1), (0, 20)]))
    pl.append(tab(compute(lab_rec[lab_rec.role == "affected"]), "Labeling recalls: recalling firm", [(0, 1), (0, 20)]))
    rnd = random_dates(groups["Recall: competitors (B5)"])
    pl.append(tab(compute(rnd), "Random dates, same competitor firms", [(0, 1), (0, 20)]))
    pd.concat(pl, ignore_index=True).to_csv(TAB / "B_placebo.csv", index=False)

    # calendar-time portfolio of recall competitors
    R = returns_wide()
    prt = []
    for lab, sub, hold in [("Recall competitors, hold [1,20]", groups["Recall: competitors (B5)"], (1, 20)),
                           ("Recalling firms, hold [1,20]", groups["Recall: recalling firm (B5)"], (1, 20))]:
        us = sub[~sub.ticker.str.contains(r"\.")]
        port = build_portfolio(us, R, hold_start=hold[0], hold_end=hold[1], min_names=3)
        if len(port) > 250:
            F = pd.read_parquet(ROOT / "data" / "interim" / "ff_daily.parquet")
            for mname, fac, rf in [("SPY market model", R[["SPY"]].dropna(), None),
                                   ("FF5 + momentum", F[["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]], F["RF"])]:
                fit = factor_alpha(port["ret"], fac, rf=rf)
                prt.append({"portfolio": lab + " (US listings)", "model": mname, "alpha_annual": fit["alpha_annual"],
                            "t_alpha": fit["t_alpha"], "p_alpha": fit["p_alpha"], "days": fit["n_days"],
                            "avg_names": port.n_names.mean(), "betas": json.dumps({k: round(v, 3) for k, v in fit["betas"].items()})})
    pd.DataFrame(prt).to_csv(TAB / "B_portfolio.csv", index=False)
    tmp = pd.concat([time_matched_placebo(groups, res, window=w) for w in [(0, 20), (0, 60)]], ignore_index=True)
    tmp.to_csv(TAB / "B_time_matched_placebo.csv", index=False)
    print(pd.concat(tabs).to_string())
    print(tmp.to_string())



def time_matched_placebo(groups: dict, res: dict, window=(0, 60), draws: int = 5, seed: int = 3, span_days: int = 180) -> pd.DataFrame:
    """Same firm, random dates within +/- span_days of the real event (and
    >= 30 days from any event of the same trigger for that firm). Controls for
    sector- or period-wide moves (e.g. a 2026 generics rally), which a
    whole-sample placebo cannot."""
    from scipy import stats
    rng = np.random.default_rng(seed)
    R = returns_wide()
    rows = []
    for lab, sub in groups.items():
        busy = {t: g.event_date.values for t, g in sub.groupby("ticker")}
        real = pd.Series({r.event_id: r.car(*window) for r in res[lab]})
        pl = []
        for e in sub.itertuples():
            if e.event_id not in real.index:
                continue
            b = e.benchmark if e.benchmark in R.columns else "SPY"
            s = R[e.ticker].dropna()
            lo, hi = e.event_date - pd.Timedelta(days=span_days), e.event_date + pd.Timedelta(days=span_days)
            cand = s.index[(s.index >= lo) & (s.index <= hi) & (s.index <= R.index.max() - pd.Timedelta(days=95))]
            far = np.ones(len(cand), bool)
            for x in busy.get(e.ticker, []):
                far &= np.abs((cand.values - x).astype("timedelta64[D]").astype(int)) > 30
            cand = cand[far]
            if len(cand) == 0:
                continue
            for d in rng.choice(cand, size=min(draws, len(cand)), replace=False):
                r = abnormal_returns("p", pd.Timestamp(d), s, R[[b]].dropna(), windows=Windows(win_end=60))
                if r is not None:
                    pl.append(r.car(*window))
        pl = pd.Series(pl)
        if len(real) < 10 or len(pl) < 10:
            continue
        pd.DataFrame({"car": pl}).to_parquet(PROC / f"B_placebo_{lab.split(' (')[0].replace(': ', '_').replace(' ', '_')}_{window[0]}_{window[1]}.parquet")
        pd.DataFrame({"car": real}).to_parquet(PROC / f"B_event_{lab.split(' (')[0].replace(': ', '_').replace(' ', '_')}_{window[0]}_{window[1]}.parquet")
        rows.append({"sample": lab, "window": str(window), "N_events": len(real), "N_placebo": len(pl),
                     "mean_event": real.mean(), "mean_placebo": pl.mean(), "diff_mean": real.mean() - pl.mean(),
                     "p_mean": stats.ttest_ind(real, pl, equal_var=False).pvalue,
                     "median_event": real.median(), "median_placebo": pl.median(),
                     "p_median": stats.mannwhitneyu(real, pl).pvalue})
    out = pd.DataFrame(rows)
    return out


if __name__ == "__main__":
    main()
