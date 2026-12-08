#!/usr/bin/env python3
"""
Step 5: models. All of them are trained on the training period only and then predict the
calibration year and the test year.

Load (MWh per hour, 24 values per day)
  naive    same hour, same weekday last week                       (reference)
  tso      the transmission system operators' own day-ahead forecast (external benchmark)
  ridge    linear regression with L2 penalty, one model per hour
  gbm      gradient-boosted trees, one model per quantile
  nn       GRU encoder over the last 96 known hours + dense decoder, quantile outputs

Solar
  persist  generation two days earlier (latest complete day)
  clim     mean clear-sky index of the last week x capacity x clear-sky irradiance
  tso      operators' day-ahead forecast (uses weather forecasts, which this project does not)
  gbm      gradient-boosted trees, one model per quantile, unconstrained
  nn       GRU network, unconstrained outputs
  nn_phys  same network, but the output layer can only produce values between 0 and the
           physical ceiling, with quantiles in the right order by construction
"""
import json
import pickle
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config as C

Q = np.array(C.QUANTILES)
NQ = len(Q)
SEQ_LEN = 96          # hours of recent history read by the GRU encoder (4 days)
N_SEEDS = 2          # networks averaged per model
BATCH = 128
MAX_EPOCHS = 150
PATIENCE = 15
torch.set_num_threads(2)


def rows_of(day_idx):
    return (np.asarray(day_idx)[:, None] * 24 + np.arange(24)[None, :]).ravel()


# ---------------------------------------------------------------------------------------------
# classical models
# ---------------------------------------------------------------------------------------------
def fit_ridge(tab, y, tr, pred_days):
    """One ridge model per hour of the day. Weekday is one-hot encoded."""
    X = tab.drop(columns=["hour"]).copy()
    for d in range(7):
        X[f"dow_{d}"] = (X["dow"] == d).astype(float)
    X = X.drop(columns=["dow"]).values.reshape(len(y), 24, -1)
    out = np.full(y.shape, np.nan)
    for h in range(24):
        m = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        m.fit(X[tr, h], y[tr, h])
        out[pred_days, h] = m.predict(X[pred_days, h])
    return out


def fit_gbm_quantiles(tab, y, tr, pred_days):
    """Histogram gradient boosting with the pinball loss, one model per quantile."""
    Xtr, ytr = tab.values[rows_of(tr)], y[tr].ravel()
    Xpr = tab.values[rows_of(pred_days)]
    out = np.full(y.shape + (NQ,), np.nan)
    for j, q in enumerate(Q):
        m = HistGradientBoostingRegressor(loss="quantile", quantile=float(q), max_iter=400,
                                          learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=40,
                                          l2_regularization=1.0, early_stopping=True,
                                          validation_fraction=0.15, n_iter_no_change=25,
                                          random_state=C.SEED)
        m.fit(Xtr, ytr)
        out[pred_days, :, j] = m.predict(Xpr).reshape(-1, 24)
    return np.sort(out, axis=-1)


# ---------------------------------------------------------------------------------------------
# neural network
# ---------------------------------------------------------------------------------------------
class QuantileGRU(nn.Module):
    """GRU encoder over the recent past, dense decoder to 24 hours x n quantiles.

    physics=False: free outputs (quantiles are sorted afterwards).
    physics=True : the decoder produces NQ+1 positive shares that sum to 1; their running sum
                   gives increasing fractions in (0, 1), which are multiplied by the physical
                   ceiling. Outputs are therefore always >= 0, <= ceiling, exactly 0 at night,
                   and correctly ordered - guaranteed by the architecture, not by a penalty.
    """

    def __init__(self, n_channels, n_day_features, physics=False, hidden=48):
        super().__init__()
        self.physics = physics
        self.gru = nn.GRU(n_channels, hidden, batch_first=True)
        n_out = 24 * (NQ + 1 if physics else NQ)
        self.decoder = nn.Sequential(
            nn.Linear(hidden + n_day_features, 128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, n_out))

    def forward(self, seq, day, ceiling=None):
        _, h = self.gru(seq)
        z = self.decoder(torch.cat([h[-1], day], dim=1))
        if not self.physics:
            return z.view(-1, 24, NQ)
        shares = torch.softmax(z.view(-1, 24, NQ + 1), dim=-1)
        fractions = torch.cumsum(shares, dim=-1)[..., :NQ]
        return fractions * ceiling.unsqueeze(-1)


def pinball_loss(pred, y):
    q = torch.tensor(Q, dtype=pred.dtype)
    diff = y.unsqueeze(-1) - pred
    return torch.maximum(q * diff, (q - 1) * diff).mean()


def train_nn(seq, day, target, ceiling, tr, pred_days, physics, label):
    """Train N_SEEDS networks with early stopping and average their quantile forecasts."""
    n_fit = int(0.85 * len(tr))
    fit, val = tr[:n_fit], tr[n_fit:]                      # validation = last 15 % of training time
    t = lambda a, i: torch.tensor(a[i], dtype=torch.float32)
    ceil_or_zero = ceiling if ceiling is not None else np.zeros_like(target)
    out, log = [], []
    for seed in range(N_SEEDS):
        torch.manual_seed(C.SEED + seed)
        rng = np.random.default_rng(C.SEED + seed)
        net = QuantileGRU(seq.shape[-1], day.shape[-1], physics)
        opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-5)
        best, best_state, wait, t0 = np.inf, None, 0, time.time()
        for epoch in range(MAX_EPOCHS):
            net.train()
            perm = rng.permutation(fit)
            for b in range(0, len(perm), BATCH):
                i = perm[b:b + BATCH]
                opt.zero_grad()
                loss = pinball_loss(net(t(seq, i), t(day, i), t(ceil_or_zero, i)), t(target, i))
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            net.eval()
            with torch.no_grad():
                v = pinball_loss(net(t(seq, val), t(day, val), t(ceil_or_zero, val)), t(target, val)).item()
            if v < best - 1e-5:
                best, wait = v, 0
                best_state = {k: p.clone() for k, p in net.state_dict().items()}
            else:
                wait += 1
                if wait >= PATIENCE:
                    break
        net.load_state_dict(best_state)
        net.eval()
        with torch.no_grad():
            p = net(t(seq, pred_days), t(day, pred_days), t(ceil_or_zero, pred_days)).numpy()
        out.append(p)
        log.append({"seed": seed, "epochs": epoch + 1, "val_pinball": best, "seconds": round(time.time() - t0, 1)})
        print(f"  {label} seed {seed}: {epoch + 1} epochs, validation pinball {best:.5f}, {time.time() - t0:.0f} s", flush=True)
    return np.sort(np.mean(out, axis=0), axis=-1), log


def sequences(channels, n_days):
    """channels: list of flat hourly arrays -> [n_days, SEQ_LEN, n_channels]; the window for day d
    ends at 09:59 on day d-1 (the issue time)."""
    flat = np.stack(channels, axis=-1)
    seq = np.zeros((n_days, SEQ_LEN, flat.shape[-1]), dtype=np.float32)
    for d in range(9, n_days):
        end = (d - 1) * 24 + C.N_MORNING
        seq[d] = flat[end - SEQ_LEN:end]
    return np.nan_to_num(seq)


# ---------------------------------------------------------------------------------------------
def main():
    with open(C.FEATURES, "rb") as f:
        F = pickle.load(f)
    days, cal, cs = F["days"], F["cal"], F["cs"]
    n = len(days)
    hour_flat = np.tile(np.arange(24), n)
    time_channels = [np.sin(2 * np.pi * hour_flat / 24), np.cos(2 * np.pi * hour_flat / 24),
                     np.repeat((cal["dow"].values >= 5).astype(float), 24)]
    lag = lambda a, k: np.r_[np.full((k,) + a.shape[1:], np.nan), a[:-k]]
    preds, info = {}, {}

    # =============================== LOAD ===============================
    y, tab, sp = F["Y"]["load"], F["tab"]["load"], F["split"]["load"]
    tr, pred_days = sp["train"], np.r_[sp["calib"], sp["test"]]
    P = {"naive": {"p": lag(y, 7)}, "tso": {"p": F["tso"]["load"]}}
    t0 = time.time(); P["ridge"] = {"p": fit_ridge(tab, y, tr, pred_days)}; t_ridge = time.time() - t0
    t0 = time.time(); P["gbm"] = {"q": fit_gbm_quantiles(tab, y, tr, pred_days)}; t_gbm = time.time() - t0
    print(f"load: ridge {t_ridge:.0f} s, gbm {t_gbm:.0f} s", flush=True)

    mu, sd = np.nanmean(y[tr]), np.nanstd(y[tr])
    z = (y - mu) / sd
    seq = sequences([z.ravel(), cs.ravel()] + time_channels, n)
    dow_onehot = np.eye(7)[cal["dow"].values]
    day = np.nan_to_num(np.concatenate(
        [lag(z, 7), lag(z, 2), lag(z, 1)[:, :C.N_MORNING], dow_onehot,
         cal[["holiday", "holiday_prev", "holiday_next", "dst", "doy_sin", "doy_cos"]].values, cs], axis=1))
    base = np.nan_to_num(lag(z, 7))                       # the network learns the correction to last week
    q_res, log = train_nn(seq, day, z - base, None, tr, pred_days, physics=False, label="load nn")
    full = np.full((n, 24, NQ), np.nan)
    full[pred_days] = (q_res + base[pred_days][..., None]) * sd + mu
    P["nn"] = {"q": full}
    preds["load"], info["load"] = P, {"ridge_s": t_ridge, "gbm_s": t_gbm, "nn": log}

    # =============================== SOLAR ===============================
    y, tab, sp = F["Y"]["solar"], F["tab"]["solar"], F["split"]["solar"]
    tr, pred_days = sp["train"], np.r_[sp["calib"], sp["test"]]
    cap, ceil, k = F["cap"], F["ceil"], np.nan_to_num(F["k"])
    kweek = tab["kday_week"].values.reshape(n, 24)
    P = {"persist": {"p": lag(y, 2)}, "clim": {"p": kweek * cap[:, None] * cs}, "tso": {"p": F["tso"]["solar"]}}
    t0 = time.time(); P["gbm"] = {"q": fit_gbm_quantiles(tab, y, tr, pred_days)}; t_gbm = time.time() - t0
    print(f"solar: gbm {t_gbm:.0f} s", flush=True)

    scale = np.nanmax(y[tr])
    ys, ceil_s = y / scale, ceil / scale
    seq = sequences([ys.ravel(), cs.ravel()] + time_channels, n)
    kd = tab[["kday_d2", "kday_d3", "kday_week", "kmorning_d1", "doy_sin", "doy_cos"]].values.reshape(n, 24, -1)[:, 0]
    day = np.nan_to_num(np.concatenate([ceil_s, lag(k, 2), kd], axis=1))
    info["solar"] = {"gbm_s": t_gbm}
    for name, physics in [("nn", False), ("nn_phys", True)]:
        q, log = train_nn(seq, day, np.nan_to_num(ys), ceil_s if physics else None, tr, pred_days,
                          physics=physics, label=f"solar {name}")
        full = np.full((n, 24, NQ), np.nan)
        full[pred_days] = q * scale
        P[name] = {"q": full}
        info["solar"][name] = log
    preds["solar"] = P

    with open(C.PREDICTIONS, "wb") as f:
        pickle.dump(preds, f)
    C.TAB.mkdir(parents=True, exist_ok=True)
    (C.TAB / "training_log.json").write_text(json.dumps(info, indent=2))
    print("saved", C.PREDICTIONS)


if __name__ == "__main__":
    main()
