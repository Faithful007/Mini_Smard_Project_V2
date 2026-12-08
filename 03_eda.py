#!/usr/bin/env python3
"""
Step 3: exploratory data analysis. Each figure answers a question that decides a modelling
choice; the numbers quoted in the report are written to outputs/tables/eda_numbers.json.

  eda_overview.png  What do the series look like over the whole period?
  eda_load.png      Which regularities does load have?        -> calendar and lag features
  eda_solar.png     How far does geometry explain solar?      -> physics ceiling, clear-sky index
  eda_netload.png   Is the system stationary? How do errors of the existing forecasts behave?
                                                             -> recent training data, quantiles
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
from common import (PALETTE, capacity_envelope, clear_sky_ghi, day_matrix, end_labels, load_clean,
                    panel_letter, physical_ceiling, set_style, to_cet)

GW = 1 / 1000.0   # MWh per hour -> GW
NUM = {}


def acf(x, max_lag):
    x = x - np.nanmean(x)
    x = np.nan_to_num(x)
    var = np.dot(x, x)
    return np.array([np.dot(x[:-k], x[k:]) / var for k in range(1, max_lag + 1)])


def fig_overview(df):
    wk = df[["load_mwh", "solar_mwh"]].assign(
        wind_mwh=df["wind_onshore_mwh"] + df["wind_offshore_mwh"]).resample("W").mean() * GW
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 4.6), sharex=True)
    for ax, col, key, name in zip(axes, ["load_mwh", "solar_mwh", "wind_mwh"], ["load", "solar", "wind"],
                                  ["Grid load", "Solar generation", "Wind generation (onshore + offshore)"]):
        ax.plot(wk.index, wk[col], color=PALETTE[key], lw=1.0)
        ax.set_title(f"{name}: weekly mean")
        ax.set_ylabel("GW")
        ax.set_ylim(0, None)
        ax.margins(x=0.01)
    fig.tight_layout()
    fig.savefig(C.FIG / "eda_overview.png")
    plt.close(fig)
    yearly = df["load_mwh"].groupby(df.index.year).mean() * GW
    NUM["load_mean_gw_by_year"] = {int(k): round(float(v), 2) for k, v in yearly.items()}
    NUM["solar_mean_gw_first_year"] = round(float(df["solar_mwh"][df.index.year == df.index.year.min()].mean() * GW), 2)
    NUM["solar_mean_gw_last_full_year"] = round(float(df["solar_mwh"][df.index.year == df.index.year.max() - 1].mean() * GW), 2)


def fig_load(df):
    local = df["load_mwh"].copy()
    local.index = df.index.tz_convert("Europe/Berlin")
    try:
        import holidays
        hol = holidays.Germany(years=sorted(set(local.index.year)))
        is_hol = np.array([d in hol for d in local.index.date])
    except ImportError:
        is_hol = np.zeros(len(local), bool)
    dow = local.index.dayofweek.values
    kind = np.where(is_hol | (dow == 6), "Sunday or public holiday", np.where(dow == 5, "Saturday", "Monday to Friday"))
    prof = local.groupby([kind, local.index.hour]).mean().unstack(0) * GW

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
    ax = axes[0]
    for name, color, ls in [("Monday to Friday", PALETTE["load"], "-"), ("Saturday", PALETTE["wind"], "-"),
                            ("Sunday or public holiday", PALETTE["naive"], "-")]:
        ax.plot(prof.index, prof[name], color=color, ls=ls)
    ax.set_xlim(0, 23)
    ax.set_xticks([0, 6, 12, 18])
    ax.set_xlabel("Hour of day (local time)")
    ax.set_ylabel("Mean load (GW)")
    ax.set_title("Mean daily profile by day type")
    end_labels(ax, 23.4, [(prof[nm].iloc[-1], short, col) for nm, short, col in
                          [("Monday to Friday", "Mon-Fri", PALETTE["load"]), ("Saturday", "Sat", PALETTE["wind"]),
                           ("Sunday or public holiday", "Sun/holiday", PALETTE["naive"])]])
    panel_letter(ax, "a")

    ax = axes[1]
    s = df["load_mwh"].values
    r = acf(s, 24 * 15)
    ax.plot(np.arange(1, len(r) + 1) / 24, r, color=PALETTE["load"], lw=0.9)
    for d in (1, 7, 14):
        ax.axvline(d, color="#BBBBBB", lw=0.6, zorder=0)
    ax.set_xticks([1, 7, 14])
    ax.set_xlabel("Lag (days)")
    ax.set_ylabel("Autocorrelation")
    ax.set_title("Autocorrelation of hourly load")
    panel_letter(ax, "b")
    NUM["load_acf"] = {"24h": round(float(r[23]), 3), "48h": round(float(r[47]), 3),
                       "168h": round(float(r[167]), 3), "336h": round(float(r[335]), 3), "84h": round(float(r[83]), 3)}

    ax = axes[2]
    month = local.groupby(local.index.month).mean() * GW
    ax.plot(month.index, month.values, color=PALETTE["load"], marker="o", ms=3)
    ax.set_xticks([1, 4, 7, 10])
    ax.set_xticklabels(["Jan", "Apr", "Jul", "Oct"])
    ax.set_ylabel("Mean load (GW)")
    ax.set_title("Mean load by month")
    ax.margins(0.06)
    panel_letter(ax, "c")
    fig.tight_layout(w_pad=2.2)
    fig.savefig(C.FIG / "eda_load.png")
    plt.close(fig)

    wd = prof["Monday to Friday"].mean()
    NUM["load_weekday_mean_gw"] = round(float(wd), 2)
    NUM["load_saturday_vs_weekday_pct"] = round(float(100 * (prof["Saturday"].mean() / wd - 1)), 1)
    NUM["load_sunday_holiday_vs_weekday_pct"] = round(float(100 * (prof["Sunday or public holiday"].mean() / wd - 1)), 1)
    NUM["load_month_max_over_min"] = round(float(month.max() / month.min()), 3)


def fig_solar(df):
    cet = to_cet(df)
    days, solar = day_matrix(cet["solar_mwh"])
    idx_utc = pd.DatetimeIndex(cet.index - pd.Timedelta(hours=C.UTC_OFFSET_H)).tz_localize("UTC")
    cs = clear_sky_ghi(idx_utc).reshape(-1, 24) / 1000.0
    cap = capacity_envelope(solar, cs)
    ceil = physical_ceiling(cap, cs)

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0))
    ax = axes[0, 0]
    grid = pd.DataFrame(solar * GW, index=days).groupby(days.month).mean()
    im = ax.imshow(grid.values, aspect="auto", origin="upper", cmap="viridis",
                   extent=[-0.5, 23.5, 12.5, 0.5])
    ax.set_yticks([1, 4, 7, 10])
    ax.set_yticklabels(["Jan", "Apr", "Jul", "Oct"])
    ax.set_xticks([0, 6, 12, 18])
    ax.set_xlabel("Hour of day (CET)")
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label("Mean solar generation (GW)", fontsize=8)
    ax.set_title("Mean solar generation by month and hour")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(True)
    panel_letter(ax, "a")

    ax = axes[0, 1]
    last = days >= days[-1] - pd.Timedelta(days=364)
    x, y = (cs[last] * cap[last, None] * GW).ravel(), (solar[last] * GW).ravel()
    ok = np.isfinite(y) & (x > 0)
    hb = ax.hexbin(x[ok], y[ok], gridsize=45, cmap="Greys", bins="log", mincnt=1, linewidths=0)
    lim = np.nanmax(x[ok]) * 1.02
    ax.plot([0, lim], [0, lim * C.CEIL_MARGIN + C.CEIL_DIFFUSE * np.nanmean(cap[last]) * GW],
            color=PALETTE["nn_phys"], lw=1.2)
    ax.text(lim * 0.40, lim * 1.0, "physical ceiling", color=PALETTE["nn_phys"], fontsize=8, ha="right")
    ax.set_xlabel("Capacity x clear-sky irradiance (GW)")
    ax.set_ylabel("Observed solar (GW)")
    ax.set_title("Observed solar against clear-sky potential,\nlast 365 days")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, None)
    panel_letter(ax, "b")

    ax = axes[1, 0]
    ax.plot(days, cap * GW, color=PALETTE["solar"])
    ax.set_ylabel("Effective capacity (GW)")
    ax.set_title("Effective solar capacity (45-day envelope)")
    ax.set_ylim(0, None)
    ax.margins(x=0.01)
    panel_letter(ax, "c")

    ax = axes[1, 1]
    denom = (cap[:, None] * cs).sum(1)
    kday = np.where(denom > 0, np.nansum(solar, 1) / denom, np.nan)
    kday[~np.isfinite(solar).all(1)] = np.nan
    ks = pd.Series(kday)
    lags = np.arange(1, 8)
    r = [ks.corr(ks.shift(int(k))) for k in lags]
    ax.plot(lags, r, color=PALETTE["solar"], marker="o", ms=3.5)
    ax.axhline(0, color="#BBBBBB", lw=0.6)
    ax.set_xlabel("Lag (days)")
    ax.set_ylabel("Autocorrelation")
    ax.set_ylim(min(-0.05, min(r) - 0.05), 1)
    ax.set_title("Autocorrelation of the daily clear-sky index")
    panel_letter(ax, "d")
    fig.tight_layout(w_pad=2.0, h_pad=1.6)
    fig.savefig(C.FIG / "eda_solar.png")
    plt.close(fig)

    obs = np.isfinite(solar)
    NUM["solar_hours_observed"] = int(obs.sum())
    NUM["solar_hours_above_ceiling"] = int(((solar > ceil) & obs).sum())
    NUM["solar_pct_above_ceiling"] = round(float(100 * ((solar > ceil) & obs).sum() / obs.sum()), 3)
    NUM["solar_night_hours"] = int(((ceil == 0) & obs).sum())
    NUM["solar_night_hours_with_generation_over_1mwh"] = int(((ceil == 0) & obs & (solar > 1)).sum())
    NUM["solar_cap_first_gw"] = round(float(cap[60] * GW), 1)
    NUM["solar_cap_last_gw"] = round(float(cap[-1] * GW), 1)
    NUM["solar_kday_acf"] = {f"lag{int(k)}": round(float(v), 3) for k, v in zip(lags, r)}
    NUM["solar_kday_mean"] = round(float(np.nanmean(kday)), 3)
    NUM["solar_kday_sd"] = round(float(np.nanstd(kday)), 3)


def fig_netload(df):
    local = df.copy()
    local.index = df.index.tz_convert("Europe/Berlin")
    net = (local["load_mwh"] - local["solar_mwh"]) * GW
    summer = net[local.index.month.isin([5, 6, 7, 8])]
    years = sorted(set(summer.dropna().index.year))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    ax = axes[0]
    greys = plt.cm.Greys(np.linspace(0.3, 0.75, max(len(years) - 1, 1)))
    for i, yr in enumerate(years):
        prof = summer[summer.index.year == yr].groupby(summer[summer.index.year == yr].index.hour).mean()
        focal = yr == years[-1]
        ax.plot(prof.index, prof.values, color=PALETTE["nn_phys"] if focal else greys[min(i, len(greys) - 1)],
                lw=1.8 if focal else 0.9, zorder=3 if focal else 2)
        if yr in (years[0], years[-1]):
            ax.text(23.4, prof.values[-1], str(yr), fontsize=7, va="center",
                    color=PALETTE["nn_phys"] if focal else "#555555")
    ax.set_xlim(0, 23)
    ax.set_xticks([0, 6, 12, 18])
    ax.set_xlabel("Hour of day (local time)")
    ax.set_ylabel("Load minus solar (GW)")
    ax.set_title("May-August load minus solar, by year")
    panel_letter(ax, "a")
    first = summer[summer.index.year == years[0]]
    lastp = summer[summer.index.year == years[-1]]
    NUM["netload_summer_midday_first_gw"] = round(float(first[first.index.hour.isin([11, 12, 13])].mean()), 1)
    NUM["netload_summer_midday_last_gw"] = round(float(lastp[lastp.index.hour.isin([11, 12, 13])].mean()), 1)
    NUM["netload_years"] = [int(years[0]), int(years[-1])]

    ax = axes[1]
    if "load_forecast_mwh" in local and local["load_forecast_mwh"].notna().any():
        err = ((local["load_forecast_mwh"] - local["load_mwh"]) * GW).dropna()
        qs = err.groupby(err.index.hour).quantile([0.05, 0.25, 0.5, 0.75, 0.95]).unstack()
        ax.fill_between(qs.index, qs[0.05], qs[0.95], color=PALETTE["tso"], alpha=0.18, lw=0)
        ax.fill_between(qs.index, qs[0.25], qs[0.75], color=PALETTE["tso"], alpha=0.35, lw=0)
        ax.plot(qs.index, qs[0.5], color=PALETTE["tso"])
        ax.axhline(0, color="#222222", lw=0.6)
        ax.text(0.02, 0.04, "line: median; bands: middle 50 % and 90 %", transform=ax.transAxes, fontsize=7, color="#555555")
        NUM["tso_load_error_gw"] = {"mean": round(float(err.mean()), 3), "sd": round(float(err.std()), 3),
                                    "p05": round(float(err.quantile(0.05)), 3), "p95": round(float(err.quantile(0.95)), 3),
                                    "excess_kurtosis": round(float(err.kurt()), 2), "skew": round(float(err.skew()), 2)}
    ax.set_xlim(0, 23)
    ax.set_xticks([0, 6, 12, 18])
    ax.set_xlabel("Hour of day (local time)")
    ax.set_ylabel("Forecast minus observed (GW)")
    ax.set_title("Operator load-forecast error by hour")
    panel_letter(ax, "b")
    fig.tight_layout(w_pad=2.4)
    fig.savefig(C.FIG / "eda_netload.png")
    plt.close(fig)


def main():
    set_style()
    C.FIG.mkdir(parents=True, exist_ok=True)
    C.TAB.mkdir(parents=True, exist_ok=True)
    df = load_clean()
    NUM["period"] = [str(df.index[0].date()), str(df.index[-1].date())]
    fig_overview(df)
    fig_load(df)
    fig_solar(df)
    fig_netload(df)
    (C.TAB / "eda_numbers.json").write_text(json.dumps(NUM, indent=2))
    print(json.dumps(NUM, indent=2))


if __name__ == "__main__":
    main()
