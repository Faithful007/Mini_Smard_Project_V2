#!/usr/bin/env python3
"""
Step 4: feature engineering.

Forecast setting: at 10:00 CET on day D-1, forecast each of the 24 hours of day D.
Only information available at that moment may be used, so every feature is built from
  - complete days up to D-2, and
  - the first 10 hours (00:00-09:59) of day D-1,
plus things known in advance (calendar, position of the sun).

Physics-derived quantities (the slowly updated state of the "digital twin"):
  cs[d, h]   clear-sky irradiance from sun position (kW/m2)
  cap[d]     effective solar capacity: a high quantile of generation / clear-sky irradiance
             over the previous 45 days, using data up to D-2 only
  ceil[d, h] physical ceiling of solar generation = margin * cap * cs (0 at night)
"""
import pickle

import numpy as np
import pandas as pd

import config as C
from common import capacity_envelope, clear_sky_ghi, day_matrix, load_clean, physical_ceiling, to_cet


def german_holidays(days: pd.DatetimeIndex) -> np.ndarray:
    """1 for nationwide public holidays. Falls back to all zeros if the package is missing."""
    try:
        import holidays
        hol = holidays.Germany(years=sorted(set(days.year)))
        return np.array([d.date() in hol for d in days], dtype=float)
    except ImportError:
        print("package 'holidays' not installed: holiday feature set to 0")
        return np.zeros(len(days))


def main():
    df = to_cet(load_clean())
    days, load = day_matrix(df["load_mwh"])
    _, solar = day_matrix(df["solar_mwh"])
    n = len(days)
    idx_utc = pd.DatetimeIndex(df.index - pd.Timedelta(hours=C.UTC_OFFSET_H)).tz_localize("UTC")
    cs = clear_sky_ghi(idx_utc).reshape(-1, 24) / 1000.0
    cap = capacity_envelope(solar, cs)
    ceil = physical_ceiling(cap, cs)

    tso = {}
    for key, col in [("load", "load_forecast_mwh"), ("solar", "solar_forecast_mwh")]:
        tso[key] = day_matrix(df[col])[1] if col in df else np.full((n, 24), np.nan)

    # ---- calendar (known in advance) ----
    hol = german_holidays(days)
    noon_berlin = (days + pd.Timedelta(hours=12)).tz_localize("Europe/Berlin")
    dst = np.array([t.dst() != pd.Timedelta(0) for t in noon_berlin], dtype=float)
    doy = days.dayofyear.values
    cal = pd.DataFrame({
        "dow": days.dayofweek.values, "holiday": hol,
        "holiday_prev": np.r_[0, hol[:-1]], "holiday_next": np.r_[hol[1:], 0],
        "dst": dst, "doy_sin": np.sin(2 * np.pi * doy / 365.25), "doy_cos": np.cos(2 * np.pi * doy / 365.25),
        "trend": np.arange(n) / 365.25,
    }, index=days)

    M = C.N_MORNING

    def lag(a, k):                      # a[d-k] aligned to d, NaN where it does not exist
        out = np.full_like(a, np.nan)
        out[k:] = a[:-k]
        return out

    hours = np.tile(np.arange(24), n)
    day_idx = np.repeat(np.arange(n), 24)

    def calendar_block():
        return {c: np.repeat(cal[c].values, 24) for c in cal.columns}

    # ---- load features ----
    morning = lag(load, 1)[:, :M]
    morning_prev_week = lag(load, 8)[:, :M]
    last24 = np.concatenate([lag(load, 2)[:, M:], morning], axis=1)
    L = {"hour": hours, **calendar_block(),
         "lag_d2": lag(load, 2).ravel(), "lag_d7": lag(load, 7).ravel(), "lag_d14": lag(load, 14).ravel(),
         "mean_d2": np.repeat(lag(load, 2).mean(1), 24), "mean_d7": np.repeat(lag(load, 7).mean(1), 24),
         "max_d7": np.repeat(lag(load, 7).max(1), 24), "min_d7": np.repeat(lag(load, 7).min(1), 24),
         "last24_mean": np.repeat(last24.mean(1), 24),
         "morning_vs_last_week": np.repeat(morning.mean(1) - morning_prev_week.mean(1), 24),
         "cs": cs.ravel()}
    for j in range(M):
        L[f"morning_h{j:02d}"] = np.repeat(morning[:, j], 24)
    tab_load = pd.DataFrame(L)

    # ---- solar features (clear-sky index k = generation / (capacity x clear-sky irradiance)) ----
    denom = cap[:, None] * cs
    k = np.where(cs > 0.02, solar / np.where(denom > 0, denom, np.nan), np.nan)

    def kday(y, den):                   # energy-weighted daily clear-sky index
        s = den.sum(1)
        return np.where(s > 0, y.sum(1) / np.where(s > 0, s, 1), np.nan)

    k_day = kday(solar, denom)
    k_morn = kday(lag(solar, 1)[:, :M], lag(denom, 1)[:, :M])
    k_d2 = lag(k_day[:, None], 2)[:, 0]
    k_morn = np.where(np.isfinite(k_morn), k_morn, k_d2)       # no daylight before 10:00 in winter
    k_week = pd.Series(k_day).shift(2).rolling(7, min_periods=3).mean().values
    S = {"hour": hours, "doy_sin": np.repeat(cal["doy_sin"].values, 24),
         "doy_cos": np.repeat(cal["doy_cos"].values, 24), "cs": cs.ravel(), "ceil": ceil.ravel(),
         "cap": np.repeat(cap, 24), "k_d2_same_hour": np.nan_to_num(lag(k, 2)).ravel(),
         "kday_d2": np.repeat(k_d2, 24), "kday_d3": np.repeat(lag(k_day[:, None], 3)[:, 0], 24),
         "kday_week": np.repeat(k_week, 24), "kmorning_d1": np.repeat(k_morn, 24),
         "lag_d2": lag(solar, 2).ravel(), "lag_d7": lag(solar, 7).ravel()}
    tab_solar = pd.DataFrame(S)

    # ---- which days can be used, and the train / calibration / test split ----
    def valid_days(y):
        ok = np.isfinite(y).all(1)
        v = ok.copy()
        for kk in list(range(1, 9)) + [14]:
            v &= np.r_[np.zeros(kk, bool), ok[:-kk]]
        return v

    split = {}
    test_start = days[-1] - pd.Timedelta(days=C.TEST_DAYS - 1)
    calib_start = test_start - pd.Timedelta(days=C.CALIB_DAYS)
    for name, y, tab in [("load", load, tab_load), ("solar", solar, tab_solar)]:
        v = valid_days(y) & np.isfinite(tab.values.reshape(n, 24, -1)).all((1, 2))
        split[name] = {"train": np.where(v & (days < calib_start))[0],
                       "calib": np.where(v & (days >= calib_start) & (days < test_start))[0],
                       "test": np.where(v & (days >= test_start))[0]}
        print(name, {s: (len(i), str(days[i[0]].date()), str(days[i[-1]].date())) for s, i in split[name].items()})

    feat = {"days": days, "Y": {"load": load, "solar": solar}, "tso": tso, "cs": cs, "cap": cap,
            "ceil": ceil, "k": k, "cal": cal, "tab": {"load": tab_load, "solar": tab_solar},
            "day_idx": day_idx, "split": split}
    with open(C.FEATURES, "wb") as f:
        pickle.dump(feat, f)

    above = (solar > ceil) & np.isfinite(solar)
    print(f"features: load {tab_load.shape}, solar {tab_solar.shape}")
    print(f"solar hours above the physical ceiling: {above.sum()} of {np.isfinite(solar).sum()} "
          f"({100 * above.mean():.3f} %)")


if __name__ == "__main__":
    main()
