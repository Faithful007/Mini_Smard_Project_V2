"""Functions shared by several pipeline steps: solar geometry, day matrices, plot style, metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd

import config as C


# ---------------------------------------------------------------------------------------------
# Physics: clear-sky irradiance
# ---------------------------------------------------------------------------------------------
def clear_sky_ghi(index_utc: pd.DatetimeIndex) -> np.ndarray:
    """Clear-sky global horizontal irradiance in W/m2 for each hour starting at `index_utc`.

    Sun position: Spencer (1971) series for declination and equation of time.
    Irradiance  : Haurwitz (1945) clear-sky model, GHI = 1098 cos(z) exp(-0.059 / cos(z)).
    The value is taken at the middle of the hour and averaged over a grid of points
    covering Germany (config.LATS x config.LONS), because SMARD reports national totals.
    """
    t = index_utc + pd.Timedelta(minutes=30)
    hour = t.hour.values + t.minute.values / 60.0
    doy = t.dayofyear.values + hour / 24.0
    g = 2 * np.pi * (doy - 1) / 365.0
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    eot_min = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                        - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    total = np.zeros(len(t))
    for lat in C.LATS:
        for lon in C.LONS:
            solar_min = hour * 60 + eot_min + 4 * lon          # true solar time in minutes
            hour_angle = np.deg2rad(solar_min / 4 - 180)
            cosz = (np.sin(np.deg2rad(lat)) * np.sin(decl)
                    + np.cos(np.deg2rad(lat)) * np.cos(decl) * np.cos(hour_angle))
            cz = np.clip(cosz, 1e-6, None)
            total += np.where(cosz > 0, 1098 * cz * np.exp(-0.059 / cz), 0.0)
    return total / (len(C.LATS) * len(C.LONS))


def capacity_envelope(solar: np.ndarray, cs: np.ndarray) -> np.ndarray:
    """Causal estimate of effective capacity for each day (uses days up to D-2)."""
    n = len(solar)
    high_sun = cs >= 0.5 * cs.max(axis=1, keepdims=True)
    ratio = np.where(high_sun & (cs > 0), solar / np.where(cs > 0, cs, np.nan), np.nan)
    cap = np.full(n, np.nan)
    for d in range(n):
        window = ratio[max(0, d - 1 - C.ENVELOPE_DAYS):max(0, d - 1)]
        if window.size and np.isfinite(window).sum() >= 24:
            cap[d] = np.nanquantile(window, C.ENVELOPE_Q)
    return pd.Series(cap).bfill().ffill().values


def physical_ceiling(cap: np.ndarray, cs: np.ndarray) -> np.ndarray:
    """Upper bound of solar generation per hour: margin x capacity x clear-sky irradiance,
    plus a small allowance for diffuse light while the sun is up. Exactly 0 at night."""
    return np.where(cs > 0, C.CEIL_MARGIN * cap[:, None] * cs + C.CEIL_DIFFUSE * cap[:, None], 0.0)


# ---------------------------------------------------------------------------------------------
# Day matrices
# ---------------------------------------------------------------------------------------------
def load_clean() -> pd.DataFrame:
    df = pd.read_csv(C.CLEAN, index_col=0, parse_dates=True)
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def to_cet(df: pd.DataFrame) -> pd.DataFrame:
    """Re-index to fixed CET (UTC+1) wall-clock time and keep whole days only."""
    out = df.copy()
    out.index = (df.index + pd.Timedelta(hours=C.UTC_OFFSET_H)).tz_localize(None)
    first = out.index[0].ceil("D")
    last = (out.index[-1] + pd.Timedelta(hours=1)).floor("D") - pd.Timedelta(hours=1)
    return out.loc[first:last]


def day_matrix(s: pd.Series) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Hourly series on a complete CET index -> (days, array of shape [n_days, 24])."""
    assert len(s) % 24 == 0, "series must cover whole days"
    days = pd.DatetimeIndex(s.index[::24].normalize())
    return days, s.values.reshape(-1, 24).astype(float)


# ---------------------------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------------------------
def pinball(y: np.ndarray, q_pred: np.ndarray, quantiles=C.QUANTILES) -> float:
    """Mean pinball (quantile) loss. y: [...], q_pred: [..., n_quantiles]."""
    q = np.asarray(quantiles)
    diff = y[..., None] - q_pred
    return float(np.nanmean(np.maximum(q * diff, (q - 1) * diff)))


def point_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    e = p - y
    return {"MAE": float(np.nanmean(np.abs(e))),
            "RMSE": float(np.sqrt(np.nanmean(e ** 2))),
            "bias": float(np.nanmean(e))}


# ---------------------------------------------------------------------------------------------
# Plot style (plain matplotlib, so the scripts run anywhere)
# ---------------------------------------------------------------------------------------------
PALETTE = {"load": "#1F3A5F", "solar": "#E69F00", "wind": "#56B4E9", "obs": "#222222",
           "naive": "#999999", "ridge": "#CC79A7", "gbm": "#009E73", "nn": "#0072B2",
           "nn_phys": "#D55E00", "tso": "#666666", "band": "#0072B2"}
MODEL_LABEL = {"naive": "Seasonal naive", "persist": "Persistence (D-2)", "clim": "Recent clear-sky index",
               "ridge": "Ridge regression", "gbm": "Gradient boosting", "nn": "GRU network",
               "nn_phys": "GRU network, physics-constrained", "tso": "Operator forecast (TSO)"}


def set_style():
    import matplotlib as mpl
    mpl.use("Agg")
    mpl.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titleweight": "regular",
        "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
        "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "axes.grid": False,
        "lines.linewidth": 1.2, "font.family": "DejaVu Sans",
    })


def end_labels(ax, x, items, min_gap=0.055, fontsize=7):
    """Write one label per line just right of the axes, pushed apart so that none overlap.
    items: list of (y_value, text, colour). Call after the y-limits are final."""
    lo, hi = ax.get_ylim()
    gap = min_gap * (hi - lo)
    placed = []
    for y, text, color in sorted(items, key=lambda it: it[0]):
        if placed and y - placed[-1] < gap:
            y = placed[-1] + gap
        placed.append(y)
        ax.text(x, y, text, color=color, fontsize=fontsize, va="center", ha="left", clip_on=False)


def panel_letter(ax, letter):
    ax.text(-0.14, 1.04, letter, transform=ax.transAxes, fontsize=10, fontweight="bold",
            va="bottom", ha="left")
