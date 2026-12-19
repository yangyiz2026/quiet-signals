"""Aggregating abnormal returns across events, and testing them.

Three tests, because each one fails in a different way:

1. Cross-sectional t-test on CARs. Simple. Ignores that events have
   different volatilities.
2. BMP test (Boehmer, Musumeci & Poulsen, 1991). Standardizes each CAR by
   its own estimation-window volatility, then uses the cross-sectional
   spread of the standardized CARs. Robust to the event itself raising
   volatility, which is common for biotech news.
3. Bootstrap. Resamples events with replacement. Makes no normality
   assumption; small-cap biotech returns are very fat-tailed.

None of these fix clustering (many events on the same day are correlated).
For that we use calendar-time portfolios (see portfolio.py).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from .abnormal import EventResult


@dataclass
class TestResult:
    window: tuple[int, int]
    n: int
    mean_car: float
    median_car: float
    t_cs: float
    p_cs: float
    z_bmp: float
    p_bmp: float
    p_boot: float
    ci_boot: tuple[float, float]
    frac_negative: float

    def as_row(self) -> dict:
        return {
            "window": f"[{self.window[0]},{self.window[1]}]",
            "N": self.n,
            "mean CAR": self.mean_car,
            "median CAR": self.median_car,
            "t (cross-sec)": self.t_cs,
            "p (cross-sec)": self.p_cs,
            "z (BMP)": self.z_bmp,
            "p (BMP)": self.p_bmp,
            "p (bootstrap)": self.p_boot,
            "95% CI low": self.ci_boot[0],
            "95% CI high": self.ci_boot[1],
            "% negative": self.frac_negative,
        }


def car_table(results: list[EventResult], start: int, end: int) -> pd.DataFrame:
    rows = []
    for r in results:
        seg = r.ar.loc[start:end]
        L = len(seg)
        if L == 0:
            continue
        car = float(seg.sum())
        # standardized CAR: divide by the CAR's estimated std. dev.
        scar = car / (r.sigma * np.sqrt(L)) if r.sigma and r.sigma > 0 else np.nan
        rows.append({"event_id": r.event_id, "car": car, "scar": scar, "L": L})
    return pd.DataFrame(rows)


def bootstrap_mean(x: np.ndarray, n_boot: int = 5000, seed: int = 0) -> tuple[float, tuple[float, float]]:
    """Two-sided bootstrap p-value for mean == 0, plus a percentile CI.

    The p-value recenters the data at zero (imposes the null), then asks how
    often a resampled mean is as extreme as the observed one.
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 2:
        return np.nan, (np.nan, np.nan)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = x[idx].mean(axis=1)
    ci = (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))
    null = (x - x.mean())[idx].mean(axis=1)
    p = float(np.mean(np.abs(null) >= abs(x.mean())))
    return p, ci


def window_test(results: list[EventResult], start: int, end: int, n_boot: int = 5000, seed: int = 0) -> TestResult:
    t = car_table(results, start, end)
    car = t["car"].to_numpy()
    n = len(car)
    if n < 2:
        raise ValueError("need at least 2 events")
    t_cs, p_cs = stats.ttest_1samp(car, 0.0)
    scar = t["scar"].dropna().to_numpy()
    z_bmp = scar.mean() / (scar.std(ddof=1) / np.sqrt(len(scar)))
    p_bmp = 2 * (1 - stats.t.cdf(abs(z_bmp), df=len(scar) - 1))
    p_boot, ci = bootstrap_mean(car, n_boot=n_boot, seed=seed)
    return TestResult(
        window=(start, end), n=n, mean_car=float(car.mean()), median_car=float(np.median(car)),
        t_cs=float(t_cs), p_cs=float(p_cs), z_bmp=float(z_bmp), p_bmp=float(p_bmp),
        p_boot=p_boot, ci_boot=ci, frac_negative=float(np.mean(car < 0)),
    )


def mean_car_path(results: list[EventResult], start: int, end: int) -> pd.DataFrame:
    """Average cumulative abnormal return by relative day, with a 95% band.

    This is the main picture: does the reaction happen on day 0 (attentive
    market) or drift in slowly over weeks (underreaction)?
    """
    mat = pd.DataFrame({r.event_id: r.ar.loc[start:end] for r in results})
    cum = mat.cumsum()
    m = cum.mean(axis=1)
    se = cum.std(axis=1, ddof=1) / np.sqrt(cum.notna().sum(axis=1))
    return pd.DataFrame({"mean_car": m, "lo": m - 1.96 * se, "hi": m + 1.96 * se, "n": cum.notna().sum(axis=1)})


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values. Use for the family of
    cross-sectional splits so we don't 'find' effects by slicing many ways."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[k] = running
    return adj
