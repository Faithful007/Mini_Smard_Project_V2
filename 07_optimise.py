#!/usr/bin/env python3
"""
Step 7: does a better forecast lead to a better decision?

Decision problem: each day at issue time, schedule a storage fleet (config.BATT_*) for the
next day so that the peak of net load (load minus solar) is as low as possible.
The schedule is fixed in advance and then meets the load that actually occurs.

  minimise   peak
  subject to peak >= forecast_net_load[t] + charge[t] - discharge[t]        for every hour t
             soc[t] = soc[t-1] + eff * charge[t] - discharge[t] / eff
             0 <= soc[t] <= E,  soc[start] = soc[end] = E / 2
             0 <= charge[t], discharge[t] <= P

Strategies differ only in the forecast they are given:
  perfect     the net load that actually occurred (upper bound on what is achievable)
  reference   seasonal-naive load minus persistence solar
  tso         operator forecasts
  point       median of this project's best models
  stochastic  two scenarios, median and a high-net-load scenario (load q95 minus solar q05);
              minimises the average of the two scenario peaks with one common schedule
"""
import json
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linprog

import config as C
from common import PALETTE, panel_letter, set_style

GW = 1 / 1000.0
T = 24
P_MAX, E_MAX, EFF = C.BATT_POWER_MW, C.BATT_ENERGY_MWH, C.BATT_EFF


def schedule(scenarios, weights):
    """Solve the linear programme. scenarios: [S, 24] net-load forecasts. Returns charge - discharge."""
    S = len(scenarios)
    n = 3 * T + S                                   # charge, discharge, soc, one peak per scenario
    c = np.zeros(n)
    c[3 * T:] = weights
    c[:2 * T] = 1e-6                                # tiny cost on throughput: no simultaneous charge and discharge
    A_ub, b_ub = [], []
    for s in range(S):
        for t in range(T):
            row = np.zeros(n)
            row[t], row[T + t], row[3 * T + s] = 1, -1, -1
            A_ub.append(row)
            b_ub.append(-scenarios[s][t])
    A_eq, b_eq = [], []
    for t in range(T):
        row = np.zeros(n)
        row[2 * T + t], row[t], row[T + t] = 1, -EFF, 1 / EFF
        if t > 0:
            row[2 * T + t - 1] = -1
        A_eq.append(row)
        b_eq.append(E_MAX / 2 if t == 0 else 0.0)
    row = np.zeros(n)
    row[3 * T - 1] = 1
    A_eq.append(row)
    b_eq.append(E_MAX / 2)
    bounds = [(0, P_MAX)] * (2 * T) + [(0, E_MAX)] * T + [(None, None)] * S
    res = linprog(c, A_ub=np.array(A_ub), b_ub=b_ub, A_eq=np.array(A_eq), b_eq=b_eq, bounds=bounds, method="highs")
    if res.status != 0:
        return np.zeros(T)
    return res.x[:T] - res.x[T:2 * T]


def main():
    set_style()
    with open(C.FEATURES, "rb") as f:
        F = pickle.load(f)
    with open(C.PREDICTIONS, "rb") as f:
        preds = pickle.load(f)
    res_all = json.loads((C.TAB / "results.json").read_text())
    bl, bs = res_all["load.best_quantile_model"], "nn_phys"   # models that also give quantiles
    Q = np.array(C.QUANTILES)
    mid = int(np.where(np.isclose(Q, 0.5))[0][0])
    pt = lambda m: m["p"] if "p" in m else m["q"][..., mid]

    te = np.intersect1d(F["split"]["load"]["test"], F["split"]["solar"]["test"])
    load, solar = F["Y"]["load"], F["Y"]["solar"]
    actual = load - solar
    L, S_ = preds["load"], preds["solar"]
    qL = L[bl]["q"]
    forecasts = {
        "perfect": lambda d: [actual[d]],
        "reference": lambda d: [pt(L["naive"])[d] - pt(S_["persist"])[d]],
        "tso": lambda d: [pt(L["tso"])[d] - pt(S_["tso"])[d]],
        "point": lambda d: [pt(L[bl])[d] - pt(S_[bs])[d]],
    }
    forecasts["stochastic"] = lambda d: [pt(L[bl])[d] - pt(S_[bs])[d], qL[d, :, -1] - S_[bs]["q"][d, :, 0]]

    out = {k: [] for k in forecasts}
    used = []
    for d in te:
        scen = {k: f(d) for k, f in forecasts.items()}
        if not all(np.isfinite(np.array(v)).all() for v in scen.values()):
            continue
        used.append(d)
        for k, v in scen.items():
            x = schedule(np.array(v), np.full(len(v), 1 / len(v)))
            out[k].append(actual[d].max() - (actual[d] + x).max())     # realised peak reduction, MW
    red = pd.DataFrame(out) * GW
    perfect = red["perfect"].mean()
    names = {"perfect": "Perfect foresight", "reference": "Reference forecasts", "tso": "Operator forecasts",
             "point": "This project, point forecast", "stochastic": "This project, two scenarios"}
    rows = [{"Forecast given to the scheduler": names[k], "Mean peak reduction (GW)": red[k].mean(),
             "Share of perfect foresight (%)": 100 * red[k].mean() / perfect,
             "Days with a higher peak (%)": 100 * (red[k] < -1e-9).mean()} for k in red.columns]
    tab = pd.DataFrame(rows)
    C.TAB.mkdir(parents=True, exist_ok=True)
    tab.to_csv(C.TAB / "storage.csv", index=False)
    (C.TAB / "storage.tex").write_text(tab.to_latex(index=False, float_format="%.2f", column_format="lrrr"))
    print(f"storage example: {len(used)} test days, fleet {P_MAX * GW:.0f} GW / {E_MAX * GW:.0f} GWh\n",
          tab.to_string(index=False, float_format="%.3f"))

    rng = np.random.default_rng(C.SEED)
    summary = {"days": len(used), "load_model": bl, "solar_model": bs, "mean_daily_peak_gw": round(float(actual[used].max(1).mean() * GW), 2),
               "table": {r["Forecast given to the scheduler"]: {k: round(float(v), 3) for k, v in r.items() if k != "Forecast given to the scheduler"} for r in rows}}
    for a, b in [("point", "reference"), ("point", "tso"), ("stochastic", "point")]:
        if a in red and b in red:
            d = (red[a] - red[b]).values
            boots = d[rng.integers(0, len(d), (2000, len(d)))].mean(1)
            summary[f"{a}_minus_{b}_gw"] = {"diff": round(float(d.mean()), 4),
                                            "ci95": [round(float(np.quantile(boots, 0.025)), 4), round(float(np.quantile(boots, 0.975)), 4)]}
            print(f"{a} - {b}: {d.mean():.3f} GW, 95 % CI [{np.quantile(boots, 0.025):.3f}, {np.quantile(boots, 0.975):.3f}]")
    res_all["storage"] = summary
    (C.TAB / "results.json").write_text(json.dumps(res_all, indent=2))

    # ---- figure ----
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.25, 1]})
    d = used[len(used) // 3]
    key = "stochastic"
    x = schedule(np.array(forecasts[key](d)), np.full(len(forecasts[key](d)), 1 / len(forecasts[key](d))))
    h = np.arange(24)
    ax = axes[0]
    ax.plot(h, actual[d] * GW, color=PALETTE["obs"], lw=1.2)
    ax.plot(h, (actual[d] + x) * GW, color=PALETTE["nn_phys"], lw=1.4)
    ax.plot(h, forecasts["point"](d)[0] * GW, color=PALETTE["nn"], lw=1.0, ls="--")
    ax.bar(h, x * GW, color="#BBBBBB", width=0.8, zorder=0)
    ax.axhline(0, color="#222222", lw=0.5)
    ax.set_xticks([0, 6, 12, 18])
    ax.set_xlabel("Hour of day (CET)")
    ax.set_ylabel("GW")
    ax.set_title(f"{F['days'][d]:%d %b %Y}: net load before (black) and after\nstorage (orange); forecast (dashed); storage power (bars)")
    panel_letter(ax, "a")

    ax = axes[1]
    order = [k for k in ["reference", "tso", "point", "stochastic", "perfect"] if k in red]
    colors = {"reference": PALETTE["naive"], "tso": PALETTE["tso"], "point": PALETTE["nn"],
              "stochastic": PALETTE["nn_phys"], "perfect": "#222222"}
    horizontal = ({"orientation": "horizontal"} if tuple(int(v) for v in matplotlib.__version__.split(".")[:2]) >= (3, 10)
                  else {"vert": False})
    bp = ax.boxplot([red[k].values for k in order], widths=0.6, showfliers=False, patch_artist=True,
                    medianprops={"color": "white", "lw": 1.2}, **horizontal)
    for patch, k in zip(bp["boxes"], order):
        patch.set(facecolor=colors[k], edgecolor=colors[k], alpha=0.85)
    ax.set_yticks(np.arange(1, len(order) + 1))
    ax.set_yticklabels([names[k].replace("This project, ", "") .capitalize() for k in order])
    ax.axvline(0, color="#222222", lw=0.5)
    ax.set_xlabel("Daily peak reduction (GW)")
    ax.set_title("Realised benefit by forecast used")
    panel_letter(ax, "b")
    fig.tight_layout(w_pad=1.5)
    C.FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIG / "results_storage.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
