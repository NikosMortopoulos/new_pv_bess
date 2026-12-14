"""Tier-1 analysis on the REAL columns only (no HEnEx/ADMIE proxies).

Real signals used:
  - Open-Meteo weather actuals   : ghi_wm2, temp_air_c, wind_mps
  - Open-Meteo historical forecast: ghi_fcst_wm2, temp_air_fcst_c, wind_fcst_mps  (short lead)
  - Open-Meteo previous-runs     : *_d1 (1-day lead), *_d2 (2-day lead)
  - Real IPTO imbalance price    : price_imb_eur_mwh

DEFERRED (need real HEnEx/ADMIE): DAM price error, DAM-vs-imbalance spread, aFRR capacity.

Outputs -> analysis/ : CSV tables + PNG plots. Key numbers printed to stdout.
"""
from __future__ import annotations

import glob
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from pv_bess_gym.models.pv import PVConfig, PVModel  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "analysis"
OUT.mkdir(parents=True, exist_ok=True)
P_AC = 550.0  # kWp nameplate for % normalisation
CAP = 999.88  # imbalance technical price cap seen in the data


def load_data() -> pd.DataFrame:
    frames = [pd.read_csv(f) for f in sorted(glob.glob(str(PROC / "greek_2025_*.csv")))]
    df = pd.concat(frames, ignore_index=True)
    df["ts"] = pd.to_datetime(df["timestamp"], utc=True)
    prev = pd.read_csv(PROC / "weather_previous_runs_2025.csv")
    prev["ts"] = pd.to_datetime(prev["timestamp"], utc=True)
    prev = prev.drop(columns=["timestamp"])
    df = df.merge(prev, on="ts", how="left").sort_values("ts").reset_index(drop=True)
    return df


def pv_series(df: pd.DataFrame) -> dict[str, np.ndarray]:
    model = PVModel(PVConfig())
    ts = pd.DatetimeIndex(df["ts"])
    out = {}
    specs = {
        "actual": ("ghi_wm2", "temp_air_c", "wind_mps"),
        "fcst_short": ("ghi_fcst_wm2", "temp_air_fcst_c", "wind_fcst_mps"),
        "fcst_d1": ("ghi_d1", "temp_air_d1", "wind_d1"),
        "fcst_d2": ("ghi_d2", "temp_air_d2", "wind_d2"),
    }
    for name, (g, t, w) in specs.items():
        print(f"  PV: computing {name} ...", flush=True)
        out[name] = model.ac_power_series(ts, df[g].to_numpy(), df[t].to_numpy(), df[w].to_numpy())
    return out


def err_stats(e: np.ndarray, mask: np.ndarray) -> dict:
    e = e[mask]
    return {
        "n": int(e.size),
        "bias_kw": float(np.mean(e)),
        "mae_kw": float(np.mean(np.abs(e))),
        "rmse_kw": float(np.sqrt(np.mean(e ** 2))),
        "bias_pct": float(np.mean(e) / P_AC * 100),
        "mae_pct": float(np.mean(np.abs(e)) / P_AC * 100),
        "rmse_pct": float(np.sqrt(np.mean(e ** 2)) / P_AC * 100),
        "p5_kw": float(np.percentile(e, 5)),
        "p50_kw": float(np.percentile(e, 50)),
        "p95_kw": float(np.percentile(e, 95)),
    }


def pv_analysis(df: pd.DataFrame, pv: dict[str, np.ndarray]) -> None:
    athens = df["ts"].dt.tz_convert("Europe/Athens")
    hour = athens.dt.hour.to_numpy()
    month = athens.dt.month.to_numpy()
    actual = pv["actual"]
    # daylight mask: any generation present in actual or any forecast
    day = (actual > 5) | (pv["fcst_short"] > 5) | (pv["fcst_d1"] > 5) | (pv["fcst_d2"] > 5)
    leads = {"fcst_short": "historical-forecast (short lead)",
             "fcst_d1": "lead day-1", "fcst_d2": "lead day-2"}

    # (1) overall, daylight-only and all-steps
    rows = []
    for k, label in leads.items():
        e = pv[k] - actual
        for scope, m in (("daylight", day), ("all_steps", np.ones_like(day, dtype=bool))):
            s = err_stats(e, m)
            s.update({"lead": label, "scope": scope})
            rows.append(s)
    overall = pd.DataFrame(rows)[["lead", "scope", "n", "bias_kw", "mae_kw", "rmse_kw",
                                  "bias_pct", "mae_pct", "rmse_pct", "p5_kw", "p50_kw", "p95_kw"]]
    overall.to_csv(OUT / "pv_forecast_error_overall.csv", index=False)

    # (2) by hour-of-day (daylight)
    by_hour = []
    for k, label in leads.items():
        e = pv[k] - actual
        for h in range(24):
            m = day & (hour == h)
            if m.sum() == 0:
                continue
            s = err_stats(e, m); s.update({"lead": label, "hour": h}); by_hour.append(s)
    pd.DataFrame(by_hour).to_csv(OUT / "pv_forecast_error_by_hour.csv", index=False)

    # (3) by month (daylight)
    by_month = []
    for k, label in leads.items():
        e = pv[k] - actual
        for mo in range(1, 13):
            m = day & (month == mo)
            s = err_stats(e, m); s.update({"lead": label, "month": mo}); by_month.append(s)
    bm = pd.DataFrame(by_month)
    bm.to_csv(OUT / "pv_forecast_error_by_month.csv", index=False)

    # plots
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for k, label in leads.items():
        sub = pd.DataFrame([r for r in by_hour if r["lead"] == label])
        ax.plot(sub["hour"], sub["rmse_pct"], marker="o", ms=3, label=label)
    ax.set_xlabel("hour of day (Athens)"); ax.set_ylabel("PV forecast RMSE (% of 550 kWp)")
    ax.set_title("PV forecast error by hour and lead (daylight)"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "pv_error_by_hour.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for k, label in leads.items():
        sub = bm[bm["lead"] == label]
        ax.plot(sub["month"], sub["rmse_pct"], marker="o", label=label)
    ax.set_xlabel("month"); ax.set_ylabel("PV forecast RMSE (% of 550 kWp)")
    ax.set_title("PV forecast error by month and lead (daylight)"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "pv_error_by_month.png", dpi=130); plt.close(fig)

    # error distribution (daylight) histogram
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for k, label in leads.items():
        e = (pv[k] - actual)[day]
        ax.hist(e, bins=120, histtype="step", density=True, label=label)
    ax.set_xlabel("PV forecast error (kW)  [forecast - actual]"); ax.set_ylabel("density")
    ax.set_title("PV forecast error distribution (daylight)"); ax.legend(); ax.grid(alpha=0.3)
    ax.set_xlim(-300, 300)
    fig.tight_layout(); fig.savefig(OUT / "pv_error_distribution.png", dpi=130); plt.close(fig)

    print("\n=== PV FORECAST ERROR (daylight, % of 550 kWp) ===")
    print(overall[overall["scope"] == "daylight"][["lead", "n", "bias_pct", "mae_pct", "rmse_pct", "p5_kw", "p95_kw"]]
          .to_string(index=False))
    # mean daytime PV for context
    print(f"mean actual PV over daylight steps: {actual[day].mean():.1f} kW; "
          f"daylight steps: {int(day.sum())} of {day.size}")
    return overall


def acf(x: np.ndarray, lags: list[int]) -> dict[int, float]:
    x = x - x.mean()
    var = np.dot(x, x)
    return {L: float(np.dot(x[:-L], x[L:]) / var) for L in lags}


def imbalance_analysis(df: pd.DataFrame) -> None:
    athens = df["ts"].dt.tz_convert("Europe/Athens")
    p = df["price_imb_eur_mwh"].to_numpy()
    hour = athens.dt.hour.to_numpy()
    month = athens.dt.month.to_numpy()
    df2 = pd.DataFrame({"p": p, "hour": hour, "month": month})

    # daily profile (by hour) and seasonal profile (by month)
    hour_prof = df2.groupby("hour")["p"].agg(["mean", "std", "median"]).reset_index()
    hour_prof.to_csv(OUT / "imb_price_by_hour.csv", index=False)
    month_prof = df2.groupby("month")["p"].agg(["mean", "std", "median"]).reset_index()
    month_prof.to_csv(OUT / "imb_price_by_month.csv", index=False)

    # negatives & cap hits by hour/month
    df2["neg"] = df2["p"] < 0
    df2["cap"] = df2["p"] >= CAP - 0.5
    neg_cap = pd.DataFrame({
        "overall_neg_frac": [df2["neg"].mean()],
        "overall_cap_frac": [df2["cap"].mean()],
        "n_neg": [int(df2["neg"].sum())],
        "n_cap": [int(df2["cap"].sum())],
        "min": [float(p.min())], "max": [float(p.max())],
        "mean": [float(p.mean())], "median": [float(np.median(p))],
    })
    neg_cap.to_csv(OUT / "imb_price_negcap_overall.csv", index=False)
    df2.groupby("hour")[["neg", "cap"]].mean().reset_index().to_csv(OUT / "imb_price_negcap_by_hour.csv", index=False)
    df2.groupby("month")[["neg", "cap"]].mean().reset_index().to_csv(OUT / "imb_price_negcap_by_month.csv", index=False)

    # autocorrelation
    lags = [1, 2, 3, 4, 8, 12, 24, 48, 96, 192, 672]  # 15min steps: 1=15m,4=1h,96=1d,672=1wk
    ac = acf(p, lags)
    pd.DataFrame({"lag_steps": lags,
                  "lag_label": ["15m", "30m", "45m", "1h", "2h", "3h", "6h", "12h", "1d", "2d", "1wk"],
                  "acf": [ac[L] for L in lags]}).to_csv(OUT / "imb_price_acf.csv", index=False)

    # in-day predictability: regress p_t on own lags (1..4) + hour-of-day (sin/cos) + prev-day same step
    n = len(p)
    L = 96  # one day
    y = p[L + 4:]
    feats = {
        "lag1": p[L + 3:-1], "lag2": p[L + 2:-2], "lag3": p[L + 1:-3], "lag4": p[L:-4],
        "sameday_prevday": p[4:-L],  # p_{t-96}
    }
    hod = hour[L + 4:]
    feats["sin_h"] = np.sin(2 * np.pi * hod / 24)
    feats["cos_h"] = np.cos(2 * np.pi * hod / 24)
    X = np.column_stack([np.ones_like(y)] + [feats[k] for k in feats])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ beta
    ss_res = np.sum((y - yhat) ** 2); ss_tot = np.sum((y - y.mean()) ** 2)
    r2_full = 1 - ss_res / ss_tot
    mae_model = np.mean(np.abs(y - yhat))
    # baselines
    naive_last = p[L + 3:-1]           # p_{t-1}
    naive_prevday = p[4:-L]            # p_{t-96}
    def r2_mae(pred):
        return (1 - np.sum((y - pred) ** 2) / ss_tot, np.mean(np.abs(y - pred)))
    r2_last, mae_last = r2_mae(naive_last)
    r2_pd, mae_pd = r2_mae(naive_prevday)
    pred = pd.DataFrame({
        "model": ["AR(4)+hour+prevday", "persistence (t-1)", "same step prev day (t-96)"],
        "r2": [r2_full, r2_last, r2_pd],
        "mae_eur_mwh": [mae_model, mae_last, mae_pd],
    })
    pred.to_csv(OUT / "imb_price_predictability.csv", index=False)

    # plots
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(hour_prof["hour"], hour_prof["mean"], marker="o", label="mean")
    ax.plot(hour_prof["hour"], hour_prof["median"], marker="s", ms=3, label="median")
    ax.set_xlabel("hour of day (Athens)"); ax.set_ylabel("imbalance price (EUR/MWh)")
    ax.set_title("Imbalance price daily profile (2025)"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "imb_price_daily_profile.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(month_prof["month"], month_prof["mean"], marker="o", label="mean")
    ax.plot(month_prof["month"], month_prof["median"], marker="s", ms=3, label="median")
    ax.set_xlabel("month"); ax.set_ylabel("imbalance price (EUR/MWh)")
    ax.set_title("Imbalance price seasonal profile (2025)"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "imb_price_seasonal_profile.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot([1, 2, 3, 4, 8, 12, 24, 48, 96, 192, 672], [ac[L2] for L2 in lags], marker="o")
    ax.set_xscale("log"); ax.set_xlabel("lag (15-min steps, log)"); ax.set_ylabel("autocorrelation")
    ax.set_title("Imbalance price autocorrelation"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "imb_price_acf.png", dpi=130); plt.close(fig)

    print("\n=== IMBALANCE PRICE STRUCTURE (price_imb_eur_mwh, 2025) ===")
    print(f"mean={p.mean():.1f}  median={np.median(p):.1f}  std={p.std():.1f}  "
          f"min={p.min():.1f}  max={p.max():.1f} EUR/MWh")
    print(f"negative: {df2['neg'].mean()*100:.1f}% ({int(df2['neg'].sum())} steps)   "
          f"at/above cap {CAP}: {df2['cap'].mean()*100:.2f}% ({int(df2['cap'].sum())} steps)")
    print("ACF:  " + "  ".join(f"{lab}={ac[L2]:.2f}" for L2, lab in
          zip(lags, ["15m", "30m", "45m", "1h", "2h", "3h", "6h", "12h", "1d", "2d", "1wk"])))
    print("Predictability (in-sample R^2 / MAE EUR/MWh):")
    print(pred.to_string(index=False))


def main() -> None:
    print("Loading data ...", flush=True)
    df = load_data()
    print(f"  {len(df)} rows, {df['ts'].iloc[0]} .. {df['ts'].iloc[-1]}")
    pv = pv_series(df)
    pv_analysis(df, pv)
    imbalance_analysis(df)
    print(f"\nWrote tables + plots to {OUT}")


if __name__ == "__main__":
    main()
