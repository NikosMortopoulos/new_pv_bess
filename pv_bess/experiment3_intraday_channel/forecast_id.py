"""Experiment 3 - CAUSAL in-day forecasters for the intraday market price price_id.

price_id (env._idp) is the continuous intraday-market price. Unlike the imbalance
price pi_IMB (Exp 2: "never observable in-day"), price_id IS revealed within the
day as the continuous market trades. A realistic in-day controller may therefore
use price_id realized UP TO the current step, plus everything known at D-1 (the
full DAM curve, PV forecast, calendar).

price_id tracks the DAM price very closely (test-split corr ~0.96, best-fit
idp ~= 0.96*dam). The genuinely in-day signal is therefore the SPREAD
    s[t] = price_id[t] - dam[t]
(test-split std ~15 EUR/MWh). All forecasters here are DAM-anchored: they predict
the spread and add it to the known DAM curve, which is the honest information set
(DAM published D-1 ~14:20; the spread is what the intraday market reveals in-day).

Forecaster ladder (all CAUSAL):
  1. persist_price  - flat persistence: price_id[u] = last observed price_id.
  2. persist_spread - persist the last observed spread onto the known DAM curve:
                      price_id[u] = dam[u] + s[last observed].   (uses observability)
  3. climatology    - DAM + TRAIN-split mean spread per time-of-day slot.
                      (uses only D-1 info; a fixed within-day profile.)
  4. learned_gbt    - one-step AR-X GBT on the spread (trained on TRAIN), features:
                      dam[u], dam_dev, slot, tod sin/cos, dow, month, weekend,
                      clim_spread[slot], and the observed lagged spread s[u-1] and a
                      short rolling mean. Iterated forward for multi-step profiles.

Leakage guards: TRAIN (Jan-Jul) wholly precedes TEST (Oct-Dec); the GBT is fit on
TRAIN rows only and never refit on TEST; climatology is a fixed TRAIN map; every
in-day feature (observed spread) uses only strictly past slots (s[u-1]); DAM is
legitimately known for the whole day at D-1. No repo source is modified.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from sklearn.ensemble import HistGradientBoostingRegressor

SEED = 0


def _calendar(ts: pd.DatetimeIndex) -> dict:
    local = ts.tz_localize(None) if ts.tz is not None else ts
    minute = local.hour * 60 + local.minute
    slot = (minute // 15).astype(int)
    angle = 2.0 * np.pi * minute.to_numpy(float) / (24 * 60)
    return {
        "slot": slot.to_numpy(),
        "tod_sin": np.sin(angle),
        "tod_cos": np.cos(angle),
        "dow": local.dayofweek.to_numpy(),
        "month": local.month.to_numpy(),
        "weekend": (local.dayofweek.to_numpy() >= 5).astype(int),
        "date": local.normalize(),
        "local": local,
    }


def build_frame(env) -> pd.DataFrame:
    ts = pd.DatetimeIndex(env._ts)
    cal = _calendar(ts)
    n = len(ts)
    dam = np.asarray(env._dam, float)
    idp = np.asarray(env._idp, float)
    df = pd.DataFrame({
        "i": np.arange(n),
        "local": cal["local"], "date": cal["date"], "slot": cal["slot"],
        "dow": cal["dow"], "month": cal["month"], "weekend": cal["weekend"],
        "tod_sin": cal["tod_sin"], "tod_cos": cal["tod_cos"],
        "dam": dam, "idp": idp, "pv_fc": np.asarray(env._pv_fc, float),
    })
    df["spread"] = df["idp"] - df["dam"]
    df["dam_daymean"] = df.groupby("date")["dam"].transform("mean")
    df["dam_dev"] = df["dam"] - df["dam_daymean"]
    # causal lagged spread (strictly past slots); within-day reset not needed because
    # the controller legitimately carries observed spread across midnight too, but we
    # keep a plain 1-step and 4-step rolling lag that only looks backward in time.
    df["spread_lag1"] = df["spread"].shift(1)
    df["spread_roll4"] = df["spread"].shift(1).rolling(4, min_periods=1).mean()
    return df


def _split_masks(env, proto):
    from pv_bess_gym.benchmark.tasks import split_days
    ts = pd.DatetimeIndex(env._ts)
    out = {}
    for split in ("train", "test"):
        days = split_days(env, split, proto)
        mask = np.zeros(len(ts), bool)
        for d in days:
            s = env.day_start_index(d)
            mask[s:s + env.episode_len] = True
        out[split] = mask
        out[split + "_days"] = days
    return out


GBT_FEATURES = ["dam", "dam_dev", "dam_daymean", "slot", "tod_sin", "tod_cos",
                "dow", "month", "weekend", "pv_fc", "clim_spread",
                "spread_lag1", "spread_roll4"]


def build(env, proto, verbose=True):
    df = build_frame(env)
    masks = _split_masks(env, proto)
    tr, te = masks["train"], masks["test"]

    # train-split climatological spread per time-of-day slot (causal fixed map)
    clim_spread = df[tr].groupby("slot")["spread"].mean()
    df["clim_spread"] = df["slot"].map(clim_spread)

    # learned one-step AR-X GBT on the spread (TRAIN only)
    Xtr = df.loc[tr, GBT_FEATURES].to_numpy(float)
    ytr = df.loc[tr, "spread"].to_numpy(float)
    ok = np.isfinite(ytr) & np.isfinite(Xtr).all(axis=1)
    gbt = HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=500, learning_rate=0.05,
        max_leaf_nodes=31, min_samples_leaf=80, l2_regularization=2.0,
        early_stopping=True, validation_fraction=0.15, n_iter_no_change=25,
        random_state=SEED)
    gbt.fit(Xtr[ok], ytr[ok])

    return {"df": df, "clim_spread": clim_spread, "gbt": gbt,
            "test_days": masks["test_days"], "train_days": masks["train_days"],
            "te_mask": te, "tr_mask": tr}


# ----------------------------------------------------------------------------
# Forward-profile forecast functions used by the dispatcher (per delivery day).
# Each returns idp_hat for slots [t, L) given info available at decision step t.
# ----------------------------------------------------------------------------

def make_day_arrays(env, d, built):
    s = env.day_start_index(d)
    gi = np.arange(s, s + env.episode_len)
    df = built["df"].iloc[gi].reset_index(drop=True)
    return {
        "gi": gi,
        "dam": df["dam"].to_numpy(float),
        "idp": df["idp"].to_numpy(float),
        "spread": df["spread"].to_numpy(float),
        "slot": df["slot"].to_numpy(int),
        "clim_spread": df["clim_spread"].to_numpy(float),
        "feat": df,
    }


def perfect_profile(day):
    """Realized price_id (ceiling); fixed within day -> open-loop LP."""
    idp = day["idp"]
    return lambda t: idp[t:], True  # (fn, is_fixed)


def clim_profile(day):
    """DAM + train climatological spread; uses only D-1 info -> fixed -> open-loop."""
    prof = day["dam"] + day["clim_spread"]
    return lambda t: prof[t:], True


def persist_profile(day):
    """Persist the last OBSERVED spread onto the known DAM curve. Updates each step
    with realized price_id -> genuinely receding (uses observability)."""
    dam = day["dam"]; spread = day["spread"]

    def fn(t):
        s_hat = spread[t - 1] if t >= 1 else day["clim_spread"][0]
        return dam[t:] + s_hat
    return fn, False


def learned_mpc_profile(day, gbt):
    """Cheap CAUSAL learned forward profile for the receding MPC: one GBT call per
    step. Nowcasts the current spread with the one-step GBT (using the last observed
    spread s[t-1]) and persists that single predicted spread forward onto the known
    DAM curve. O(L) GBT calls per day (vs O(L^2) for a fully iterated rollout). The
    DAM shape -- which dominates the arbitrage decision -- is known exactly; the GBT
    only sharpens the near-term spread level."""
    dam = day["dam"]; spread = day["spread"]; feat = day["feat"]
    X = feat[GBT_FEATURES].to_numpy(float)
    lag1_col = GBT_FEATURES.index("spread_lag1"); roll4_col = GBT_FEATURES.index("spread_roll4")

    def fn(t):
        if t == 0:
            s_hat = day["clim_spread"][0]
        else:
            row = X[t].copy()
            row[lag1_col] = spread[t - 1]
            row[roll4_col] = np.mean(spread[max(0, t - 4):t])
            s_hat = float(gbt.predict(row.reshape(1, -1))[0])
        return dam[t:] + s_hat
    return fn, False


def learned_profile(day, gbt):
    """Iterated one-step AR-X GBT spread forecast anchored on known DAM. Uses observed
    spread up to t-1 -> genuinely receding (uses observability)."""
    dam = day["dam"]; spread = day["spread"]; feat = day["feat"]
    L = len(dam)
    base = feat[GBT_FEATURES].to_numpy(float).copy()
    lag1_col = GBT_FEATURES.index("spread_lag1")
    roll4_col = GBT_FEATURES.index("spread_roll4")

    def fn(t):
        # iterate forward from the last observed spread
        out = np.empty(L - t)
        recent = list(spread[max(0, t - 4):t])  # observed tail
        prev = spread[t - 1] if t >= 1 else day["clim_spread"][0]
        for j, u in enumerate(range(t, L)):
            row = base[u].copy()
            row[lag1_col] = prev
            r4 = (np.mean(recent[-4:]) if recent else prev)
            row[roll4_col] = r4
            s_u = float(gbt.predict(row.reshape(1, -1))[0])
            out[j] = dam[u] + s_u
            recent.append(s_u); prev = s_u
        return out
    return fn, False


# ----------------------------------------------------------------------------
# Part A skill evaluation: causal forward forecast of price_id at fixed horizons.
# ----------------------------------------------------------------------------

def _metrics(y, yhat):
    y = np.asarray(y, float); yhat = np.asarray(yhat, float)
    m = np.isfinite(y) & np.isfinite(yhat)
    y, yhat = y[m], yhat[m]
    mae = float(np.mean(np.abs(y - yhat)))
    rmse = float(np.sqrt(np.mean((y - yhat) ** 2)))
    ss_res = float(np.sum((y - yhat) ** 2)); ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"MAE": mae, "RMSE": rmse, "R2": r2, "n": int(m.sum())}


def evaluate_skill(env, built, horizons=(1, 4, 16), verbose=True):
    """Causal forward-forecast skill of price_id on TEST, two complementary views.

    (A) Day-start full-day profile (decision at t=0, the D-1 information set plus the
        first observed spread): MAE/R2/Kendall-tau of the 96-slot profile vs realized
        price_id, averaged over days. tau = dispatch-relevant within-day rank order.
        Directly comparable to Exp 2's within-day-fixed profile. The learned forecaster
        is iterated forward once per day here.
    (B) Horizon-h one-shot skill (pooled over all test slots): the forecast of
        price_id[u] made h steps earlier (decision at u-h). Shows how observability
        lets near-term forecasts beat the day-ahead profile. persist/climatology are
        vectorized; the learned column is the native one-step (h=1) GBT, applied with
        the realized h-ago spread as its lag for h>1 (a causal direct proxy).
    """
    df = built["df"]; gbt = built["gbt"]; L = env.episode_len
    test_days = built["test_days"]
    names = ("persist_price", "persist_spread", "climatology", "learned_gbt")

    pooled = {h: {name: {"y": [], "yh": []} for name in names} for h in horizons}
    day_tau = {name: [] for name in names}
    day_mae = {name: [] for name in names}
    all_idp, all_spread = [], []

    for d in test_days:
        day = make_day_arrays(env, d, built)
        dam = day["dam"]; idp = day["idp"]; spread = day["spread"]; clim = day["clim_spread"]
        feat = day["feat"]
        all_idp.append(idp); all_spread.append(spread)

        # one-step learned spread (vectorized over the whole day; lag1 = realized s[u-1])
        X = feat[GBT_FEATURES].to_numpy(float)
        s_learn_1 = gbt.predict(X)             # uses spread_lag1 column = realized shift(1)

        # ---- (B) pooled horizon-h one-shot ----
        for h in horizons:
            u = np.arange(h, L)
            t = u - h
            pooled[h]["persist_price"]["y"].append(idp[u]); pooled[h]["persist_price"]["yh"].append(idp[t])
            pooled[h]["persist_spread"]["y"].append(idp[u]); pooled[h]["persist_spread"]["yh"].append(dam[u] + spread[t])
            pooled[h]["climatology"]["y"].append(idp[u]); pooled[h]["climatology"]["yh"].append(dam[u] + clim[u])
            if h == 1:
                yh = dam[u] + s_learn_1[u]
            else:
                # direct causal proxy: GBT with lag replaced by realized s[u-h]
                Xh = X[u].copy()
                Xh[:, GBT_FEATURES.index("spread_lag1")] = spread[t]
                Xh[:, GBT_FEATURES.index("spread_roll4")] = spread[t]
                yh = dam[u] + gbt.predict(Xh)
            pooled[h]["learned_gbt"]["y"].append(idp[u]); pooled[h]["learned_gbt"]["yh"].append(yh)

        # ---- (A) day-start full-day profiles ----
        prof0 = {
            "persist_price": np.full(L, dam[0] + clim[0]),   # no price seen yet -> clim level
            "persist_spread": dam + clim[0],                 # persist the clim spread (no obs yet at t=0)
            "climatology": dam + clim,
            "learned_gbt": learned_profile(day, gbt)[0](0),  # iterated from the day's start
        }
        for name in names:
            p = np.asarray(prof0[name], float)
            tau, _ = kendalltau(p, idp)
            day_tau[name].append(tau)
            day_mae[name].append(float(np.mean(np.abs(p - idp))))

    idp_all = np.concatenate(all_idp); spread_all = np.concatenate(all_spread)
    skill = {}
    for name in names:
        skill[name] = {
            "day_start_profile_MAE": float(np.nanmean(day_mae[name])),
            "day_start_profile_tau": float(np.nanmean(day_tau[name])),
        }
        for h in horizons:
            y = np.concatenate(pooled[h][name]["y"]); yh = np.concatenate(pooled[h][name]["yh"])
            m = _metrics(y, yh)
            skill[name][f"h{h}_MAE"] = m["MAE"]; skill[name][f"h{h}_R2"] = m["R2"]
    if verbose:
        print(f"\nprice_id causal forecast skill on TEST ({len(test_days)} days; "
              f"realized std={np.nanstd(idp_all):.1f} EUR/MWh; "
              f"dam-anchored spread std={np.nanstd(spread_all):.1f}):")
        hdr = f"  {'forecaster':14s} {'profMAE':>8s} {'profTAU':>8s}"
        for h in horizons:
            hdr += f" {('h'+str(h)+'MAE'):>8s} {('h'+str(h)+'R2'):>8s}"
        print(hdr)
        for name, s in skill.items():
            line = f"  {name:14s} {s['day_start_profile_MAE']:8.2f} {s['day_start_profile_tau']:8.3f}"
            for h in horizons:
                line += f" {s[f'h{h}_MAE']:8.2f} {s[f'h{h}_R2']:+8.3f}"
            print(line)
    skill["_meta"] = {"realized_std": float(np.nanstd(idp_all)),
                      "spread_std": float(np.nanstd(spread_all)),
                      "horizons": list(horizons)}
    return skill


if __name__ == "__main__":
    from pv_bess_gym.benchmark.tasks import make_task_env, load_protocol
    proto = load_protocol()
    env = make_task_env("T1-Nominal", protocol=proto)
    built = build(env, proto)
    evaluate_skill(env, built)
