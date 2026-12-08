#!/usr/bin/env python3
"""
Step 6: evaluation on the held-out test year.

  1. point accuracy of every model (MAE, RMSE, bias, skill against the reference)
  2. paired day-block bootstrap of MAE differences (are the differences real?)
  3. prediction intervals: raw quantiles, then conformal calibration on the calibration year
     (conformalised quantile regression, one correction per hour of the day)
  4. physical consistency of the solar forecasts
  5. figures and LaTeX tables; every number quoted in the report goes to results.json
"""
import json
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
from common import MODEL_LABEL, PALETTE, end_labels, panel_letter, pinball, point_metrics, set_style

Q = np.array(C.QUANTILES)
MID = int(np.where(np.isclose(Q, 0.5))[0][0])
GW = 1 / 1000.0
TOL = 1.0     # MWh: violations smaller than this are treated as rounding
RES = {}


def point_of(m):
    return m["p"] if "p" in m else m["q"][..., MID]


def bootstrap_mae_diff(y, a, b, n_boot=2000, seed=C.SEED):
    """Mean daily MAE(a) - MAE(b) with a 95 % interval, resampling whole days."""
    da, db = np.nanmean(np.abs(a - y), 1), np.nanmean(np.abs(b - y), 1)
    ok = np.isfinite(da) & np.isfinite(db)
    d = (da - db)[ok]
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    return float(d.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975)), int(len(d))


def conformal_offsets(y, q, alpha=0.10):
    """Per-hour additive widening of the [q05, q95] interval so that it covers 1 - alpha."""
    score = np.maximum(q[..., 0] - y, y - q[..., -1])       # [days, 24], negative when inside
    n = score.shape[0]
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return np.nanquantile(score, level, axis=0)


def interval_stats(y, lo, hi):
    return {"coverage": float(np.nanmean((y >= lo) & (y <= hi))), "width": float(np.nanmean(hi - lo))}


def latex_table(df, path, fmt):
    body = df.to_latex(index=False, escape=True, float_format=fmt, column_format="l" + "r" * (df.shape[1] - 1))
    path.write_text(body)


def evaluate_target(name, F, P, reference, unit_scale, extra_norm):
    y_all = F["Y"][name]
    te, ca = F["split"][name]["test"], F["split"][name]["calib"]
    y = y_all[te]
    rows, ivals = [], []
    ref_mae = point_metrics(y, point_of(P[reference])[te])["MAE"]
    for key, m in P.items():
        p = point_of(m)[te]
        if not np.isfinite(p).any():
            continue
        pm = point_metrics(y, p)
        n_missing = int((~np.isfinite(p)).sum())
        row = {"Model": MODEL_LABEL[key], "MAE (GW)": pm["MAE"] * GW, "RMSE (GW)": pm["RMSE"] * GW,
               "Bias (GW)": pm["bias"] * GW, extra_norm[0]: extra_norm[1](y, p),
               "Skill (%)": 100 * (1 - pm["MAE"] / ref_mae)}
        rows.append(row)
        RES[f"{name}.{key}"] = {**{k: round(float(v), 4) for k, v in row.items() if k != "Model"},
                                "hours_without_forecast": n_missing}
        if "q" in m:
            q_te, q_ca = m["q"][te], m["q"][ca]
            raw = interval_stats(y, q_te[..., 0], q_te[..., -1])
            off = conformal_offsets(y_all[ca], q_ca)
            lo, hi = q_te[..., 0] - off, q_te[..., -1] + off
            if name == "solar":
                lo = np.clip(lo, 0, None)
                if key == "nn_phys":
                    hi = np.minimum(hi, F["ceil"][te])
                hi = np.maximum(hi, lo)
            cal = interval_stats(y, lo, hi)
            emp = [float(np.nanmean(y <= q_te[..., j])) for j in range(len(Q))]
            ivals.append({"Model": MODEL_LABEL[key], "Pinball (GW)": pinball(y, q_te) * GW,
                          "Raw coverage (%)": 100 * raw["coverage"], "Raw width (GW)": raw["width"] * GW,
                          "Calibrated coverage (%)": 100 * cal["coverage"], "Calibrated width (GW)": cal["width"] * GW})
            RES[f"{name}.{key}"].update({"pinball_gw": round(pinball(y, q_te) * GW, 4),
                                         "raw_cov": round(100 * raw["coverage"], 1), "raw_width_gw": round(raw["width"] * GW, 3),
                                         "cal_cov": round(100 * cal["coverage"], 1), "cal_width_gw": round(cal["width"] * GW, 3),
                                         "empirical_quantile_levels": [round(e, 3) for e in emp]})
            m["lo90"], m["hi90"] = np.full(y_all.shape, np.nan), np.full(y_all.shape, np.nan)
            m["lo90"][te], m["hi90"][te] = lo, hi
    tab = pd.DataFrame(rows).sort_values("MAE (GW)")
    tab.to_csv(C.TAB / f"metrics_{name}.csv", index=False)
    latex_table(tab, C.TAB / f"metrics_{name}.tex", "%.2f")
    iv = pd.DataFrame(ivals).sort_values("Pinball (GW)")
    iv.to_csv(C.TAB / f"intervals_{name}.csv", index=False)
    latex_table(iv, C.TAB / f"intervals_{name}.tex", "%.2f")
    print(f"\n{name.upper()} - test year, {len(te)} days\n", tab.to_string(index=False, float_format='%.3f'),
          "\n", iv.to_string(index=False, float_format='%.3f'))
    return tab


def best_own(tab, exclude=("Operator forecast (TSO)",)):
    inv = {v: k for k, v in MODEL_LABEL.items()}
    for label in tab["Model"]:
        if label not in exclude:
            return inv[label]


def fig_load(F, P, best, best_q):
    days, y = F["days"], F["Y"]["load"]
    te = F["split"]["load"]["test"]
    start = te[len(te) // 2]
    start -= days[start].dayofweek                       # begin on a Monday
    wk = np.arange(start, start + 7)
    x = np.arange(7 * 24) / 24
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    m = P[best_q]
    if "lo90" in m:
        ax.fill_between(x, m["lo90"][wk].ravel() * GW, m["hi90"][wk].ravel() * GW, color=PALETTE["band"], alpha=0.2, lw=0)
    ax.plot(x, y[wk].ravel() * GW, color=PALETTE["obs"], lw=1.3)
    ax.plot(x, point_of(m)[wk].ravel() * GW, color=PALETTE[best_q], lw=1.1)
    ax.set_xticks(np.arange(7) + 0.5)
    ax.set_xticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Load (GW)")
    ax.set_title(f"One test week from {days[wk[0]]:%d %b %Y}: observed (black), {MODEL_LABEL[best_q].lower()}\n(colour), calibrated 90 % interval (shaded)")
    ax.margins(x=0.01)
    panel_letter(ax, "a")

    ax = axes[1]
    ends = []
    for key in ["naive", "tso", "ridge", "gbm", "nn"]:
        p = point_of(P[key])[te]
        if np.isfinite(p).any():
            mae_h = np.nanmean(np.abs(p - y[te]), 0) * GW
            ax.plot(np.arange(24), mae_h, color=PALETTE[key], lw=1.6 if key == best else 1.0)
            ends.append((mae_h[-1], {"naive": "Naive", "tso": "Operator", "ridge": "Ridge", "gbm": "Boosting", "nn": "GRU"}[key], PALETTE[key]))
    ax.set_xlim(0, 23)
    ax.set_xticks([0, 6, 12, 18])
    ax.set_ylim(0, None)
    end_labels(ax, 23.4, ends)
    ax.set_xlabel("Hour of day (CET)")
    ax.set_ylabel("Mean absolute error (GW)")
    ax.set_title("Error by hour, test year")
    panel_letter(ax, "b")
    fig.tight_layout(w_pad=1.5)
    fig.savefig(C.FIG / "results_load.png")
    plt.close(fig)


def fig_reliability(F, preds):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for ax, name, letter in zip(axes, ["load", "solar"], "ab"):
        te = F["split"][name]["test"]
        y = F["Y"][name][te]
        mask = np.ones_like(y, bool) if name == "load" else F["ceil"][te] > 0   # daylight hours only
        ax.plot([0, 1], [0, 1], color="#BBBBBB", lw=0.8, zorder=0)
        for key, m in preds[name].items():
            if "q" in m:
                emp = [np.nanmean((y <= m["q"][te][..., j])[mask]) for j in range(len(Q))]
                ax.plot(Q, emp, marker="o", ms=3.5, color=PALETTE[key], label=MODEL_LABEL[key])
        ax.set_xticks(Q)
        ax.set_xticklabels([f"{q:.2f}" for q in Q])
        ax.set_xlabel("Nominal quantile level")
        ax.set_title(("Load" if name == "load" else "Solar, daylight hours") + ": are the quantiles honest?")
        ax.legend(loc="upper left")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        panel_letter(ax, letter)
    axes[0].set_ylabel("Share of observations below the quantile")
    fig.tight_layout()
    fig.savefig(C.FIG / "results_reliability.png")
    plt.close(fig)


def physics_table_and_fig(F, P):
    y, ceil = F["Y"]["solar"], F["ceil"]
    te = F["split"]["solar"]["test"]
    night = ceil[te] == 0
    rows = []
    for key in ["persist", "clim", "tso", "gbm", "nn", "nn_phys"]:
        m = P[key]
        p = point_of(m)[te]
        if not np.isfinite(p).any():
            continue
        hi = m["q"][te][..., -1] if "q" in m else p
        lo = m["q"][te][..., 0] if "q" in m else p
        rows.append({"Model": MODEL_LABEL[key],
                     "Negative (%)": 100 * np.nanmean(lo < -TOL),
                     "Generation at night (%)": 100 * np.nanmean(hi[night] > TOL),
                     "Above ceiling (%)": 100 * np.nanmean((hi > ceil[te] + TOL)[~night]),
                     "Largest violation (GW)": float(np.nanmax(np.maximum(np.maximum(-lo, hi - ceil[te]), 0))) * GW})
        RES[f"physics.{key}"] = {k: round(float(v), 3) for k, v in rows[-1].items() if k != "Model"}
    obs_above = 100 * np.nanmean(y[te] > ceil[te])
    RES["physics.observed_above_ceiling_pct"] = round(float(obs_above), 3)
    tab = pd.DataFrame(rows)
    tab.to_csv(C.TAB / "physics_solar.csv", index=False)
    latex_table(tab, C.TAB / "physics_solar.tex", "%.2f")
    print("\nSOLAR - physical consistency (test year; share of hours; lower quantile for 'negative', upper quantile\n"
          "for the other columns, point forecast where a model has no quantiles; 'above ceiling' counts daylight hours)\n",
          tab.to_string(index=False, float_format="%.3f"), f"\nobserved hours above ceiling: {obs_above:.3f} %")

    days = F["days"]
    mid = te[len(te) // 2]
    wk = np.arange(mid, mid + 4)
    x = np.arange(4 * 24) / 24
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for ax, key, letter in zip(axes, ["nn", "nn_phys"], "ab"):
        m = P[key]
        ax.plot(x, ceil[wk].ravel() * GW, color="#999999", lw=0.9, ls="--")
        ax.fill_between(x, m["q"][wk][..., 0].ravel() * GW, m["q"][wk][..., -1].ravel() * GW,
                        color=PALETTE[key], alpha=0.25, lw=0)
        ax.plot(x, m["q"][wk][..., MID].ravel() * GW, color=PALETTE[key], lw=1.1)
        ax.plot(x, y[wk].ravel() * GW, color=PALETTE["obs"], lw=1.2)
        ax.axhline(0, color="#222222", lw=0.5)
        ax.set_xticks(np.arange(4) + 0.5)
        ax.set_xticklabels([f"{d:%d %b}" for d in days[wk]])
        ax.tick_params(axis="x", length=0)
        ax.set_title(MODEL_LABEL[key])
        ax.margins(x=0.01)
        panel_letter(ax, letter)
    axes[0].set_ylabel("Solar generation (GW)")
    fig.tight_layout()
    fig.text(0.01, -0.03, "Black: observed. Dashed: physical ceiling. Colour: median forecast and 5-95 % range.",
             fontsize=8, color="#444444", ha="left")
    fig.savefig(C.FIG / "results_solar_physics.png")
    plt.close(fig)


def main():
    set_style()
    C.FIG.mkdir(parents=True, exist_ok=True)
    C.TAB.mkdir(parents=True, exist_ok=True)
    with open(C.FEATURES, "rb") as f:
        F = pickle.load(f)
    with open(C.PREDICTIONS, "rb") as f:
        preds = pickle.load(f)

    mape = ("MAPE (%)", lambda y, p: float(100 * np.nanmean(np.abs(p - y) / y)))
    cap_te = F["cap"][F["split"]["solar"]["test"]].mean()
    nmae = ("MAE (% of capacity)", lambda y, p: float(100 * np.nanmean(np.abs(p - y)) / cap_te))
    tab_load = evaluate_target("load", F, preds["load"], "naive", GW, mape)
    tab_solar = evaluate_target("solar", F, preds["solar"], "persist", GW, nmae)
    RES["solar.capacity_test_gw"] = round(float(cap_te * GW), 1)

    for name, tab, ref in [("load", tab_load, "naive"), ("solar", tab_solar, "persist")]:
        te = F["split"][name]["test"]
        y = F["Y"][name][te]
        best = best_own(tab)
        RES[f"{name}.best_own"] = best
        qm = {k: RES[f"{name}.{k}"]["pinball_gw"] for k, m in preds[name].items() if "q" in m}
        RES[f"{name}.best_quantile_model"] = min(qm, key=qm.get)
        RES[f"{name}.test_days"] = int(len(te))
        RES[f"{name}.test_period"] = [str(F["days"][te[0]].date()), str(F["days"][te[-1]].date())]
        RES[f"{name}.train_days"] = int(len(F["split"][name]["train"]))
        for other in [ref, "tso"]:
            b = point_of(preds[name][other])[te]
            if np.isfinite(b).any():
                d, lo, hi, n = bootstrap_mae_diff(y, point_of(preds[name][best])[te], b)
                RES[f"{name}.{best}_minus_{other}_mae_gw"] = {"diff": round(d * GW, 4), "ci95": [round(lo * GW, 4), round(hi * GW, 4)], "days": n}
                print(f"{name}: MAE({best}) - MAE({other}) = {d * GW:.3f} GW, 95 % CI [{lo * GW:.3f}, {hi * GW:.3f}], {n} days")
    d, lo, hi, n = bootstrap_mae_diff(F["Y"]["solar"][F["split"]["solar"]["test"]],
                                      point_of(preds["solar"]["nn_phys"])[F["split"]["solar"]["test"]],
                                      point_of(preds["solar"]["nn"])[F["split"]["solar"]["test"]])
    RES["solar.nn_phys_minus_nn_mae_gw"] = {"diff": round(d * GW, 4), "ci95": [round(lo * GW, 4), round(hi * GW, 4)], "days": n}
    print(f"solar: MAE(nn_phys) - MAE(nn) = {d * GW:.3f} GW, 95 % CI [{lo * GW:.3f}, {hi * GW:.3f}]")

    fig_load(F, preds["load"], RES["load.best_own"], RES["load.best_quantile_model"])
    fig_reliability(F, preds)
    physics_table_and_fig(F, preds["solar"])
    with open(C.PREDICTIONS, "wb") as f:                  # now also holds the calibrated intervals
        pickle.dump(preds, f)
    (C.TAB / "results.json").write_text(json.dumps(RES, indent=2))


if __name__ == "__main__":
    main()
