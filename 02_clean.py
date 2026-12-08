#!/usr/bin/env python3
"""
Step 2: clean the raw SMARD file and write a data-quality report.

Rules (each one is counted in outputs/tables/data_quality.csv):
  1. keep one row per hour on a complete UTC index; drop exact duplicate timestamps
  2. negative generation or load, and zero load, are physically impossible -> set to missing
     (prices may be negative and are left alone)
  3. gaps of up to 3 consecutive hours are filled by linear interpolation
  4. longer gaps stay missing; days that contain them are excluded later, never invented
  5. trailing hours with no load value (the still-incomplete present) are cut off
  6. nuclear generation after the last reactor closed is set to 0, not missing
Checks that do not change the data:
  - energy balance: published residual load vs. load - solar - wind
  - spikes: hours more than 6 robust standard deviations from the same hour in the
    surrounding four weeks
"""
import json

import numpy as np
import pandas as pd

import config as C

MAX_GAP_H = 3


def gap_runs(is_na: pd.Series) -> pd.Series:
    """Length of the run of missing values that each missing hour belongs to (0 if present)."""
    grp = (is_na != is_na.shift()).cumsum()
    return is_na.groupby(grp).transform("sum").where(is_na, 0)


def main():
    raw = pd.read_csv(C.RAW, index_col=0)
    raw.index = pd.to_datetime(raw.index, utc=True)
    n_dup = int(raw.index.duplicated().sum())
    raw = raw[~raw.index.duplicated()].sort_index()
    full = pd.date_range(raw.index.min(), raw.index.max(), freq="h", tz="UTC", name="timestamp_utc")
    df = raw.reindex(full)

    # rule 5: cut the incomplete end
    last_ok = df["load_mwh"].last_valid_index()
    df = df.loc[:last_ok]

    report = []
    for col in df.columns:
        s = df[col]
        n_missing_raw = int(s.isna().sum())
        n_impossible = 0
        if col != "price_eur_mwh":
            bad = s < 0
            if col == "load_mwh":
                bad |= s == 0
            n_impossible = int(bad.sum())
            s = s.mask(bad)
        if col == "nuclear_mwh" and s.notna().any():
            s = s.where(s.index <= s.last_valid_index(), 0.0)   # rule 6
        runs = gap_runs(s.isna())
        n_short = int(((runs > 0) & (runs <= MAX_GAP_H)).sum())
        n_long = int((runs > MAX_GAP_H).sum())
        filled = s.interpolate(method="time", limit=MAX_GAP_H, limit_area="inside")
        s = filled.where(runs <= MAX_GAP_H, np.nan)               # rule 4: long gaps stay missing
        df[col] = s
        report.append({"series": col, "hours": len(s), "missing_raw": n_missing_raw,
                       "impossible_values": n_impossible, "filled_short_gaps": n_short,
                       "left_missing_long_gaps": n_long, "longest_gap_h": int(runs.max()),
                       "min": float(s.min()), "median": float(s.median()), "max": float(s.max())})

    # check: energy balance
    balance = {}
    need = ["residual_load_mwh", "load_mwh", "solar_mwh", "wind_onshore_mwh", "wind_offshore_mwh"]
    if all(c in df for c in need):
        own = df["load_mwh"] - df["solar_mwh"] - df["wind_onshore_mwh"] - df["wind_offshore_mwh"]
        d = (df["residual_load_mwh"] - own).dropna()
        balance = {"hours_compared": int(d.size), "mean_abs_diff_mwh": float(d.abs().mean()),
                   "p99_abs_diff_mwh": float(d.abs().quantile(0.99)),
                   "share_within_1_mwh": float((d.abs() <= 1).mean())}

    # check: spikes in load
    s = df["load_mwh"]
    by_hour = s.groupby(s.index.hour)
    med = by_hour.transform(lambda x: x.rolling(28, center=True, min_periods=7).median())
    mad = by_hour.transform(lambda x: (x - x.rolling(28, center=True, min_periods=7).median())
                            .abs().rolling(28, center=True, min_periods=7).median())
    n_spikes = int(((s - med).abs() > 6 * 1.4826 * mad).sum())

    C.DATA.mkdir(exist_ok=True)
    C.TAB.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.CLEAN, float_format="%.2f")
    pd.DataFrame(report).to_csv(C.TAB / "data_quality.csv", index=False)
    summary = {"first_hour_utc": str(df.index[0]), "last_hour_utc": str(df.index[-1]),
               "hours": len(df), "series": df.shape[1], "duplicate_timestamps_dropped": n_dup,
               "energy_balance": balance, "load_spikes_flagged": n_spikes}
    (C.TAB / "data_quality.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(pd.DataFrame(report).to_string(index=False))


if __name__ == "__main__":
    main()
