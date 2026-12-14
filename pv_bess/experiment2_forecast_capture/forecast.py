"""Experiment 2 - realistic imbalance-price (pi_IMB) forecasters.

Builds three pi_IMB forecasters on the benchmark's own timeline and evaluates
them walk-forward on the TEST split (Oct-Dec 2025, the same 91 days as Exp 1):

  (1) PERSISTENCE  - seasonal-naive: the last *published* realized pi_IMB at the
                     same time-of-day. Because IPTO publishes the IMBABE
                     imbalance file only days after the delivery week
                     (envs/information.py: "never observable in-day"), the most
                     recent published same-slot value is ~1-2 weeks old.
  (2) CLIMATOLOGY  - mean realized pi_IMB per time-of-day slot over the TRAIN
                     split only.
  (3) LEARNED GBT  - HistGradientBoostingRegressor on decision-time features,
                     trained on the TRAIN split, applied walk-forward on TEST.

INFORMATION SET (decision time = D-1 for the delivery day; nothing about the
delivery day's pi_IMB is published intraday, so the forecast profile for a day
is fixed at the day's start):
  - DAM price of the slot          env._dam     (HEnEx DAM, published D-1 ~14:20)
  - PV forecast of the slot         env._pv_fc   (D-1 short-lead weather forecast)
  - time-of-day (slot 0..95, sin/cos)
  - calendar: day-of-week, month, weekend flag
  - lagged realized pi_IMB, RESPECTING the weekly publication lag: only
    imbalance values whose IMBABE week was published before the decision day
    are used (weekly batch, PUB_DELAY_DAYS after week end).
  - train-split time-of-day / (slot,weekend) climatology of pi_IMB (a fixed map
    learned on TRAIN, applied everywhere - causal because TRAIN precedes TEST).

Leakage guards: train precedes test in time; every lagged-imbalance feature is
gated by the weekly publication cut-off; the GBT is fit on TRAIN rows only and
never refit on test targets. No repo source is modified.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingRegressor

# IMBABE weekly file assumed published PUB_DELAY_DAYS after the delivery week
# ends (Sun 24:00). 2 days => week W usable from Tue 00:00 of week W+1. The
# forecasters lean on train-climatology + DAM, not on fresh persistence, so the
# result is insensitive to this within a week or two (documented in README).
PUB_DELAY_DAYS = 2
RECENT_DAYS = 7          # window for "recent published" same-slot features
SEED = 0


def _calendar(ts: pd.DatetimeIndex) -> dict:
    local = ts.tz_localize(None) if ts.tz is not None else ts
    minute = local.hour * 60 + local.minute
    slot = (minute // 15).astype(int)
    angle = 2.0 * np.pi * minute.to_numpy(float) / (24 * 60)
    date = local.normalize()
    return {
        "slot": slot.to_numpy(),
        "tod_sin": np.sin(angle),
        "tod_cos": np.cos(angle),
        "dow": local.dayofweek.to_numpy(),
        "month": local.month.to_numpy(),
        "weekend": (local.dayofweek.to_numpy() >= 5).astype(int),
        "date": date,
        "local": local,
    }


def _available_from(local: pd.DatetimeIndex) -> np.ndarray:
    """Local timestamp from which each row's realized pi_IMB is observable.

    Weekly IMBABE batch: the ISO week (Mon..Sun) containing the row is published
    PUB_DELAY_DAYS after the week ends (the Monday 00:00 that starts the next
    week, plus the delay)."""
    # start of the ISO week (Monday 00:00) for each row
    week_start = (local.normalize() - pd.to_timedelta(local.dayofweek, unit="D"))
    week_end = week_start + pd.Timedelta(days=7)          # next Monday 00:00
    return (week_end + pd.Timedelta(days=PUB_DELAY_DAYS)).to_numpy()


def build_frame(env) -> pd.DataFrame:
    """Full-timeline feature frame with causal lag features and split tags."""
    ts = pd.DatetimeIndex(env._ts)
    cal = _calendar(ts)
    n = len(ts)
    imb = np.asarray(env._imb, float)
    df = pd.DataFrame({
        "i": np.arange(n),
        "local": cal["local"],
        "date": cal["date"],
        "slot": cal["slot"],
        "dow": cal["dow"],
        "month": cal["month"],
        "weekend": cal["weekend"],
        "tod_sin": cal["tod_sin"],
        "tod_cos": cal["tod_cos"],
        "dam": np.asarray(env._dam, float),
        "pv_fc": np.asarray(env._pv_fc, float),
        "imb": imb,
        "avail_from": _available_from(cal["local"]),
    })
    # per-day DAM shape feature (DAM known fully at D-1)
    df["dam_daymean"] = df.groupby("date")["dam"].transform("mean")
    df["dam_dev"] = df["dam"] - df["dam_daymean"]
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


def _causal_lag_features(df: pd.DataFrame, day_dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Per target day, same-slot published-imbalance features (weekly-lag gated).

    For each day (its midnight start as the decision cut-off), uses only rows
    whose avail_from <= cut-off. Vectorized per day over the 96 slots.
    """
    local = pd.DatetimeIndex(df["local"].to_numpy())
    avail = pd.DatetimeIndex(df["avail_from"].to_numpy())
    slot = df["slot"].to_numpy()
    imb = df["imb"].to_numpy()
    date = pd.DatetimeIndex(df["date"].to_numpy())

    feats = {k: np.full(len(df), np.nan) for k in
             ("imb_lag_slot", "imb_slot_mean7", "imb_daymean_recent", "imb_std7")}

    # pre-index rows by slot for fast same-slot lookups
    order = np.argsort(local.values)  # chronological (already sorted, but safe)
    for dd in day_dates:
        cut = dd  # local midnight of the target delivery day = decision cut-off
        usable = avail.values <= cut.to_datetime64()
        if not usable.any():
            continue
        u_local = local.values[usable]
        u_slot = slot[usable]
        u_imb = imb[usable]
        # most recent usable day present
        u_dates = pd.DatetimeIndex(local[usable]).normalize()
        last_day = u_dates.max()
        recent_cut = last_day - pd.Timedelta(days=RECENT_DAYS - 1)
        recent = pd.DatetimeIndex(u_dates) >= recent_cut
        daymean_recent = np.nanmean(u_imb[pd.DatetimeIndex(u_dates) == last_day])
        std7 = np.nanstd(u_imb[recent])
        # target rows for this day
        tgt = np.flatnonzero(date.values == dd.to_datetime64())
        for s in range(96):
            same = u_slot == s
            if not same.any():
                continue
            # chronological order within same slot
            ss_local = u_local[same]
            ss_imb = u_imb[same]
            o = np.argsort(ss_local)
            ss_imb = ss_imb[o]
            ss_dates = pd.DatetimeIndex(pd.DatetimeIndex(ss_local[o]).normalize())
            last_val = ss_imb[-1]
            m7 = np.nanmean(ss_imb[ss_dates >= recent_cut])
            rows_s = tgt[slot[tgt] == s]
            feats["imb_lag_slot"][rows_s] = last_val
            feats["imb_slot_mean7"][rows_s] = m7
            feats["imb_daymean_recent"][rows_s] = daymean_recent
            feats["imb_std7"][rows_s] = std7
    for k, v in feats.items():
        df[k] = v
    return df


def _metrics(y, yhat):
    y = np.asarray(y, float); yhat = np.asarray(yhat, float)
    m = np.isfinite(y) & np.isfinite(yhat)
    y, yhat = y[m], yhat[m]
    mae = float(np.mean(np.abs(y - yhat)))
    rmse = float(np.sqrt(np.mean((y - yhat) ** 2)))
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"MAE": mae, "RMSE": rmse, "R2": r2, "n": int(m.sum())}


GBT_FEATURES = ["slot", "tod_sin", "tod_cos", "dow", "month", "weekend",
                "dam", "dam_dev", "dam_daymean", "pv_fc",
                "imb_lag_slot", "imb_slot_mean7", "imb_daymean_recent", "imb_std7",
                "clim_slot", "clim_slot_wknd"]


def build_forecasters(env, proto, verbose=True):
    """Returns dict with per-row predictions for each forecaster on TEST rows,
    the skill table, and a callable that maps a test day index -> forecast imb
    profile (len 96) for each forecaster (used by the dispatcher)."""
    df = build_frame(env)
    masks = _split_masks(env, proto)
    tr, te = masks["train"], masks["test"]
    train_days = masks["train_days"]; test_days = masks["test_days"]

    # ---- train-split climatology features (causal: train precedes test) ----
    tr_df = df[tr]
    clim_slot = tr_df.groupby("slot")["imb"].mean()
    clim_slot_wknd = tr_df.groupby(["slot", "weekend"])["imb"].mean()
    df["clim_slot"] = df["slot"].map(clim_slot)
    df["clim_slot_wknd"] = [clim_slot_wknd.get((s, w), np.nan)
                            for s, w in zip(df["slot"], df["weekend"])]

    # ---- causal lag features for ALL train+test days (each day gated) ----
    all_day_dates = pd.DatetimeIndex(sorted(set(
        [df["date"].iloc[env.day_start_index(d)] for d in list(train_days) + list(test_days)]
    )))
    df = _causal_lag_features(df, all_day_dates)

    # ============ Forecaster 1: PERSISTENCE (same-slot last published) ========
    df["pred_persist"] = df["imb_lag_slot"]

    # ============ Forecaster 2: CLIMATOLOGY (train, per slot) =================
    df["pred_clim"] = df["clim_slot"]

    # ============ Forecaster 3: LEARNED GBT ==================================
    Xtr = df.loc[tr, GBT_FEATURES].to_numpy(float)
    ytr = df.loc[tr, "imb"].to_numpy(float)
    ok = np.isfinite(ytr)
    # Absolute-error loss (robust to the pi_IMB spikes), with internal early
    # stopping on a validation slice of TRAIN only (no test peeking for model
    # selection). Hyperparameters are fixed a priori, not tuned on test.
    gbt = HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=600, learning_rate=0.05,
        max_leaf_nodes=31, min_samples_leaf=60, l2_regularization=2.0,
        early_stopping=True, validation_fraction=0.15, n_iter_no_change=25,
        random_state=SEED)
    gbt.fit(Xtr[ok], ytr[ok])
    df["pred_gbt"] = gbt.predict(df[GBT_FEATURES].to_numpy(float))

    # ---- skill on TEST split ----
    te_df = df[te]
    skill = {}
    for name, col in [("persistence", "pred_persist"),
                      ("climatology", "pred_clim"),
                      ("learned_gbt", "pred_gbt")]:
        skill[name] = _metrics(te_df["imb"], te_df[col])
    if verbose:
        print(f"pi_IMB skill on TEST ({int(te.sum())} steps, realized std="
              f"{np.nanstd(te_df['imb']):.1f} EUR/MWh):")
        for name, s in skill.items():
            print(f"  {name:12s} MAE={s['MAE']:7.2f}  RMSE={s['RMSE']:7.2f}  R2={s['R2']:+.3f}")

    # profiles per test day for the dispatcher
    def day_profiles(d):
        s = env.day_start_index(d); gi = np.arange(s, s + env.episode_len)
        sub = df.iloc[gi]
        return {
            "perfect": sub["imb"].to_numpy(float),
            "persistence": sub["pred_persist"].to_numpy(float),
            "climatology": sub["pred_clim"].to_numpy(float),
            "learned_gbt": sub["pred_gbt"].to_numpy(float),
        }

    return {"df": df, "skill": skill, "day_profiles": day_profiles,
            "test_days": test_days, "gbt": gbt}


if __name__ == "__main__":
    from pv_bess_gym.benchmark.tasks import make_task_env, load_protocol
    proto = load_protocol()
    env = make_task_env("T1-Nominal", protocol=proto)
    out = build_forecasters(env, proto)
