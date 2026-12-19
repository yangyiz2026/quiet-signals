"""Study A: do completion-date delays predict underperformance?

Outputs (results/):
- tables/A_main.csv              tests for delays, by window (A1, A2)
- tables/A_placebo.csv           accelerations and big pharma (P-A)
- tables/A_cross_section.csv     splits for A4-A7, with Holm-adjusted p
- tables/A_portfolio.csv         calendar-time alpha (handles clustering)
- tables/A_robustness.csv        other models, thresholds, samples
- figures/A_car_paths.png        the main picture
- figures/A_cross_section.png
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..common.http import ROOT
from ..common.prices import avg_dollar_volume, returns_wide
from ..eventstudy import Windows, abnormal_returns, build_portfolio, factor_alpha, holm, mean_car_path, window_test

PROC = ROOT / "data" / "processed"
TAB = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures"
WINDOWS = [(0, 1), (2, 20), (2, 60), (0, 60), (-5, -1)]
INK, MUTED = "#1f2a44", "#8a94a6"
COLORS = {"delay": "#c4462b", "accel": "#2b7bc4", "big": "#8a94a6"}


def ff() -> pd.DataFrame:
    f = pd.read_parquet(ROOT / "data" / "interim" / "ff_daily.parquet")
    return f


def compute(events: pd.DataFrame, bench: str = "XBI", model: str = "market_model", win: Windows | None = None,
            factors: bool = False) -> tuple[list, pd.DataFrame]:
    R = returns_wide()
    if factors:
        F = ff()
        bm, rf = F[["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]], F["RF"]
    else:
        bm, rf = R[[bench]].dropna(), None
    res, log = [], []
    for e in events.itertuples():
        if e.ticker not in R.columns:
            log.append((e.event_id, "no prices"))
            continue
        r = abnormal_returns(e.event_id, e.event_date, R[e.ticker].dropna(), bm, model="factor" if factors else model,
                             windows=win, rf=rf)
        if r is None:
            log.append((e.event_id, "insufficient data"))
            continue
        res.append(r)
    return res, pd.DataFrame(log, columns=["event_id", "dropped_because"])


def table(results, label: str, windows=WINDOWS, winsor: float | None = None) -> pd.DataFrame:
    rows = []
    for a, b in windows:
        rs = results
        if winsor:
            cars = pd.Series({r.event_id: r.car(a, b) for r in rs})
            lo, hi = cars.quantile(winsor), cars.quantile(1 - winsor)
            keep = set(cars[(cars >= lo) & (cars <= hi)].index)
            rs = [r for r in rs if r.event_id in keep]
        if len(rs) < 10:
            continue
        t = window_test(rs, a, b)
        rows.append({"sample": label, **t.as_row()})
    return pd.DataFrame(rows)


def plot_paths(paths: dict[str, pd.DataFrame], path, title):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for (lab, p), c in zip(paths.items(), [COLORS["delay"], COLORS["accel"], COLORS["big"], "#5b8c5a"]):
        ax.plot(p.index, p.mean_car * 100, color=c, lw=2, label=f"{lab} (N={int(p.n.max())})")
        ax.fill_between(p.index, p.lo * 100, p.hi * 100, color=c, alpha=0.12, lw=0)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.axvline(0, color=MUTED, lw=0.8, ls="--")
    ax.set_xlabel("Trading days relative to registry update (day 0)")
    ax.set_ylabel("Mean cumulative abnormal return (%)")
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def cross_sections(ev: pd.DataFrame, res: list, window=(2, 60)) -> pd.DataFrame:
    car = pd.Series({r.event_id: r.car(*window) for r in res}, name="car")
    d = ev.set_index("event_id").join(car, how="inner")
    d["adv"] = [avg_dollar_volume(t, dt) for t, dt in zip(d.ticker, d.event_date)]
    splits = {
        "A4 concentration: <=5 active trials vs >5": d.n_active <= 5,
        "A5 attention: bottom vs top tercile dollar volume": (d.adv <= d.adv.quantile(1 / 3), d.adv >= d.adv.quantile(2 / 3)),
        "A6 phase: Phase 3 vs Phase 1": (d.phase == "Phase 3", d.phase == "Phase 1"),
        "A7 enrollment shortfall: actual < 80% of planned vs >= 80%": (d.enroll_shortfall < 0.8, d.enroll_shortfall >= 0.8),
        "size of delay: >=12 months vs 3-6 months": (d.shift_months >= 12, d.shift_months.between(3, 6)),
        "status: terminated/suspended vs not": d.any_terminated.astype(bool),
    }
    from scipy import stats
    rows = []
    for name, spec in splits.items():
        a, b = spec if isinstance(spec, tuple) else (spec, ~spec)
        x, y = d.car[a.fillna(False)].dropna(), d.car[b.fillna(False)].dropna()
        if len(x) < 10 or len(y) < 10:
            rows.append({"split": name, "N_a": len(x), "N_b": len(y)})
            continue
        t, p = stats.ttest_ind(x, y, equal_var=False)
        rows.append({"split": name, "N_a": len(x), "mean_a": x.mean(), "N_b": len(y), "mean_b": y.mean(),
                     "diff": x.mean() - y.mean(), "t": t, "p": p})
    out = pd.DataFrame(rows)
    ok = out.p.notna()
    adj = holm(dict(zip(out.split[ok], out.p[ok])))
    out["p_holm"] = out.split.map(adj)
    d.reset_index().to_parquet(PROC / "A_event_level.parquet", index=False)
    return out


def portfolio(ev: pd.DataFrame, hold=(2, 60)) -> pd.DataFrame:
    R = returns_wide()
    F = ff()
    rows = []
    for lab, sub in [("delay, small/mid firms", ev[(ev.type == "delay") & ~ev.big_pharma]),
                     ("accel, small/mid firms", ev[(ev.type == "accel") & ~ev.big_pharma]),
                     ("delay, big pharma", ev[(ev.type == "delay") & ev.big_pharma])]:
        port = build_portfolio(sub, R, hold_start=hold[0], hold_end=hold[1], min_names=5)
        if len(port) < 250:
            continue
        for mname, fac in [("XBI market model", R[["XBI"]].dropna()),
                           ("FF5 + momentum", F[["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]])]:
            rf = F["RF"] if mname.startswith("FF5") else None
            y = port["ret"] if rf is not None else port["ret"]
            fit = factor_alpha(y, fac, rf=rf)
            rows.append({"portfolio": lab, "model": mname, "alpha_daily": fit["alpha_daily"], "alpha_annual": fit["alpha_annual"],
                         "t_alpha": fit["t_alpha"], "p_alpha": fit["p_alpha"], "days": fit["n_days"],
                         "avg_names": port.n_names.mean(), "betas": json.dumps({k: round(v, 3) for k, v in fit["betas"].items()})})
    return pd.DataFrame(rows)


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    ev = pd.read_parquet(PROC / "firm_events.parquet")
    ev = ev[ev.event_date >= "2016-06-01"]
    main_ev = ev[ev.score >= 100]
    groups = {
        "Delays, small/mid firms": main_ev[(main_ev.type == "delay") & ~main_ev.big_pharma],
        "Accelerations, small/mid firms (placebo)": main_ev[(main_ev.type == "accel") & ~main_ev.big_pharma],
        "Delays, big pharma (placebo)": main_ev[(main_ev.type == "delay") & main_ev.big_pharma],
    }
    results, drops, tabs, paths = {}, [], [], {}
    for lab, sub in groups.items():
        res, log = compute(sub)
        results[lab] = res
        log["sample"] = lab
        drops.append(log)
        tabs.append(table(res, lab))
        paths[lab.split(" (")[0]] = mean_car_path(res, -10, 60)
        print(lab, "events:", len(sub), "with returns:", len(res))
    allt = pd.concat(tabs, ignore_index=True)
    allt[allt["sample"].str.startswith("Delays, small")].to_csv(TAB / "A_main.csv", index=False)
    allt[~allt["sample"].str.startswith("Delays, small")].to_csv(TAB / "A_placebo.csv", index=False)
    pd.concat(drops).to_csv(TAB / "A_dropped_events.csv", index=False)
    plot_paths(paths, FIG / "A_car_paths.png", "Stock reaction to clinical-trial completion-date changes")

    cs = cross_sections(groups["Delays, small/mid firms"], results["Delays, small/mid firms"])
    cs.to_csv(TAB / "A_cross_section.csv", index=False)
    portfolio(main_ev).to_csv(TAB / "A_portfolio.csv", index=False)

    # robustness
    rob = []
    d = groups["Delays, small/mid firms"]
    r_spy, _ = compute(d, bench="SPY")
    rob.append(table(r_spy, "market model vs SPY", [(0, 1), (2, 60)]))
    r_ff, _ = compute(d[d.event_date <= "2026-08-01"], factors=True)
    rob.append(table(r_ff, "FF5 + momentum", [(0, 1), (2, 60)]))
    r_ma, _ = compute(d, model="market_adjusted")
    rob.append(table(r_ma, "market-adjusted (XBI)", [(0, 1), (2, 60)]))
    rob.append(table(results["Delays, small/mid firms"], "winsorized 1%/99%", [(0, 1), (2, 60)], winsor=0.01))
    for thr in [6, 12]:
        sub = d[d.shift_months >= thr]
        ids = set(sub.event_id)
        rob.append(table([r for r in results["Delays, small/mid firms"] if r.event_id in ids], f"delay >= {thr} months", [(0, 1), (2, 60)]))
    low = ev[(ev.score == 90) & (ev.type == "delay") & ~ev.big_pharma]
    r_low, _ = compute(low)
    rob.append(table(r_low, "low-confidence name matches only", [(0, 1), (2, 60)]))
    # clean events: no other event for the same firm in the prior 60 days
    d2 = d.sort_values("event_date")
    prev = main_ev.sort_values("event_date").groupby("ticker").event_date.shift()
    clean_ids = set()
    for t, g in main_ev.sort_values("event_date").groupby("ticker"):
        dates = g.event_date.tolist()
        for i, row in enumerate(g.itertuples()):
            if row.type == "delay" and not row.big_pharma and (i == 0 or (row.event_date - dates[i - 1]).days > 60):
                clean_ids.add(row.event_id)
    rob.append(table([r for r in results["Delays, small/mid firms"] if r.event_id in clean_ids], "no other event in prior 60 days", [(0, 1), (2, 60)]))
    # Registry-attention test: re-date each event to when the sponsor SUBMITTED the
    # update (private) instead of when it was POSTED (public). A reaction centred on
    # the submission date points to another disclosure channel (e.g. a press release).
    sub_ev = d.dropna(subset=["submitted_date"]).copy()
    sub_ev = sub_ev[(sub_ev.event_date - sub_ev.submitted_date).dt.days >= 3]
    sub_ev["event_id"] = sub_ev.event_id + "|submitted"
    sub_ev["event_date"] = sub_ev.submitted_date
    r_sub, _ = compute(sub_ev)
    rob.append(table(r_sub, "dated by SUBMISSION (posting >= 3 days later)", [(-1, 1), (0, 1), (2, 60)]))
    ids = set(e.replace("|submitted", "") for e in sub_ev.event_id)
    rob.append(table([r for r in results["Delays, small/mid firms"] if r.event_id in ids], "same events dated by POSTING", [(-1, 1), (0, 1), (2, 60)]))
    lag = (d.event_date - d.submitted_date).dt.days
    pd.DataFrame({"stat": ["median days submitted->posted", "share >= 3 days"], "value": [lag.median(), (lag >= 3).mean()]}).to_csv(TAB / "A_registry_lag.csv", index=False)
    pd.concat(rob, ignore_index=True).to_csv(TAB / "A_robustness.csv", index=False)
    print(allt.to_string())


if __name__ == "__main__":
    main()
