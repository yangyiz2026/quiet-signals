"""Headline table and verdict figure: naive vs matched-placebo estimates.

For each main hypothesis:
- naive: mean CAR of the events, 95% bootstrap CI against zero
- matched: mean CAR of the events minus mean CAR of the same firms on
  placebo dates (Study A: random dates away from events; Study B: random
  dates within +/-180 days), 95% bootstrap CI
- MDE: minimum detectable effect at 80% power, 5% two-sided
  (2.8 x standard error of the matched difference)

All CARs are winsorized at 1%/99% within each group so a handful of
lottery-like moves (buyouts, +300% readouts) cannot drive the answer.
Raw (unwinsorized) versions are in the per-study tables.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common.http import ROOT

PROC, TAB, FIG = ROOT / "data" / "processed", ROOT / "results" / "tables", ROOT / "results" / "figures"


def wins(x: pd.Series) -> np.ndarray:
    x = pd.Series(x).dropna()
    return x.clip(x.quantile(0.01), x.quantile(0.99)).to_numpy()


def boot_ci(a: np.ndarray, b: np.ndarray | None = None, reps: int = 4000, seed: int = 0):
    rng = np.random.default_rng(seed)
    ma = a[rng.integers(0, len(a), (reps, len(a)))].mean(1)
    if b is None:
        d, est = ma, a.mean()
    else:
        mb = b[rng.integers(0, len(b), (reps, len(b)))].mean(1)
        d, est = ma - mb, a.mean() - b.mean()
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return est, lo, hi, max(p, 1 / reps), d.std(ddof=1)


def rows():
    out = []
    a_ev = pd.read_parquet(PROC / "A_event_level.parquet").car
    a_pl = pd.read_parquet(PROC / "A_placebo_random_delay.parquet").car
    acc_pl = pd.read_parquet(PROC / "A_placebo_random_accel.parquet")
    from .trials.analysis_extra import accel_event_level
    acc_ev = accel_event_level().car
    specs = [
        ("A1  Trial delay → firm (small/mid), 3 months", a_ev, a_pl, "-"),
        ("A   Trial acceleration → firm (mirror), 3 months", acc_ev, acc_pl.car, "+"),
        ("B1  Shortage → competitors, 3 months", pd.read_parquet(PROC / "B_event_Shortage_competitors_0_60.parquet").car,
         pd.read_parquet(PROC / "B_placebo_Shortage_competitors_0_60.parquet").car, "+"),
        ("B4  Shortage → affected firm, 3 months", pd.read_parquet(PROC / "B_event_Shortage_affected_firms_0_60.parquet").car,
         pd.read_parquet(PROC / "B_placebo_Shortage_affected_firms_0_60.parquet").car, "-"),
        ("B5  Recall → competitors, 1 month", pd.read_parquet(PROC / "B_event_Recall_competitors_0_20.parquet").car,
         pd.read_parquet(PROC / "B_placebo_Recall_competitors_0_20.parquet").car, "+"),
        ("B5  Recall → recalling firm, 1 month", pd.read_parquet(PROC / "B_event_Recall_recalling_firm_0_20.parquet").car,
         pd.read_parquet(PROC / "B_placebo_Recall_recalling_firm_0_20.parquet").car, "-"),
    ]
    for name, ev, pl, sign in specs:
        e, p_ = wins(ev), wins(pl)
        n_est, n_lo, n_hi, n_p, _ = boot_ci(e)
        m_est, m_lo, m_hi, m_p, se = boot_ci(e, p_)
        out.append({"hypothesis": name, "predicted_sign": sign, "N_events": len(e), "N_placebo": len(p_),
                    "naive_est": n_est, "naive_lo": n_lo, "naive_hi": n_hi, "naive_p": n_p,
                    "matched_est": m_est, "matched_lo": m_lo, "matched_hi": m_hi, "matched_p": m_p,
                    "MDE_80pct_power": 2.8 * se})
    return pd.DataFrame(out)


def plot(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9, 4.8))
    y = np.arange(len(df))[::-1]
    for i, r in enumerate(df.itertuples()):
        yy = y[i]
        ax.plot([r.naive_lo * 100, r.naive_hi * 100], [yy + 0.15] * 2, color="#c9ced8", lw=3, solid_capstyle="round")
        ax.plot(r.naive_est * 100, yy + 0.15, "o", color="#8a94a6", ms=6)
        col = "#1f2a44"
        ax.plot([r.matched_lo * 100, r.matched_hi * 100], [yy - 0.15] * 2, color=col, lw=3, solid_capstyle="round")
        ax.plot(r.matched_est * 100, yy - 0.15, "o", color=col, ms=7)
    ax.axvline(0, color="#c4462b", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{h}  (pred. {s})" for h, s in zip(df.hypothesis, df.predicted_sign)], fontsize=9)
    ax.set_xlabel("Cumulative abnormal return, % (95% bootstrap CI, winsorized 1/99)")
    ax.set_title("Naive estimate (grey) vs. matched-placebo estimate (dark)", loc="left", fontsize=11, color="#1f2a44")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "verdict.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    df = rows()
    df.to_csv(TAB / "headline.csv", index=False)
    plot(df)
    pd.set_option("display.width", 250)
    print(df.round(4).to_string())


def spread_test(reps: int = 4000, seed: int = 1) -> dict:
    """EXPLORATORY (post hoc): (delay - its placebo) - (accel - its placebo).
    If registry dates carry information, delays and accelerations should move
    apart. Each side is benchmarked to its own matched placebo."""
    from .trials.analysis_extra import accel_event_level
    rng = np.random.default_rng(seed)
    d_e = wins(pd.read_parquet(PROC / "A_event_level.parquet").car)
    d_p = wins(pd.read_parquet(PROC / "A_placebo_random_delay.parquet").car)
    a_e = wins(accel_event_level().car)
    a_p = wins(pd.read_parquet(PROC / "A_placebo_random_accel.parquet").car)
    bm = lambda x: x[rng.integers(0, len(x), (reps, len(x)))].mean(1)
    dist = (bm(d_e) - bm(d_p)) - (bm(a_e) - bm(a_p))
    est = (d_e.mean() - d_p.mean()) - (a_e.mean() - a_p.mean())
    lo, hi = np.percentile(dist, [2.5, 97.5])
    p = 2 * min((dist <= 0).mean(), (dist >= 0).mean())
    out = {"test": "EXPLORATORY: (delay - placebo) - (accel - placebo), CAR[2,60], winsorized",
           "estimate": est, "ci_lo": lo, "ci_hi": hi, "p": max(p, 1 / reps)}
    pd.DataFrame([out]).to_csv(TAB / "A_spread_exploratory.csv", index=False)
    return out
