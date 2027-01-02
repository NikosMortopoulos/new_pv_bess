"""Original point-in-time feature engine (Stages 1 and 2, workbook alignment).
Publication timing assumptions are retained; this is not a verified historical vintage archive.
"""
from __future__ import annotations
from pathlib import Path
import math
import numpy as np
import pandas as pd

LAG = 5                 # 75-min realised-observation lag (>= 70-min horizon)


TRAIL = 4               # 1-hour trailing window for the price-level anchor


GATE_STEPS = (0, 32, 64)


DA_FORECASTS = [        # known D-1 / at the intraday auctions -> per-step, gate-causal
    "Load_Forecast_GR",
    "RES_Forecast_GR_DAM", "RES_Forecast_GR_IDA1", "RES_Forecast_GR_IDA2", "RES_Forecast_GR_IDA3",
    "Solar_Forecast_GR", "Wind_Forecast_GR", "Agg_Gen_Forecast_GR",
    "ISP_Req_GR_IDA1", "ISP_Req_GR_IDA2", "ISP_Req_GR_IDA3",
    "Mean_Temperature_2m", "isHoliday", "quarter_of_day", "season",
]


RT_CONTEMP = [          # contemporaneous realised -> excluded as features, used lagged only
    "System_Imbalance_Real_Time_version",
    "activatedEnergyUp_RealTime", "activatedEnergyDown_RealTime",
    "Actual_Load_GR", "Solar_Production_RT_GR", "Wind_Production_RT_GR",
]


SI_COL = "System_Imbalance_Real_Time_version"


SI_LAG96 = "System_Imbalance_Real_Time_version_lag_96"   # 24h, gate-causal per-step


W6_COL = "System_Imbalance_W6_version"                   # EXCLUDED (leak)


def _shift(a, k):
    """a[i] -> a[i-k]; first k entries NaN (look back k steps)."""
    out = np.full_like(a, np.nan, dtype=float)
    if k < len(a):
        out[k:] = a[:len(a) - k]
    return out


def load_aligned(env, xlsx_path):
    """Align workbook columns onto env's full-year index on the exact UTC instant."""
    df = pd.read_excel(xlsx_path, sheet_name="Sheet1")
    t = pd.to_datetime(df["timestamp"], utc=True)
    df = df.assign(_utc=t).set_index("_utc").sort_index()
    df = df[~df.index.duplicated(keep="first")]
    env_utc = env._ts.tz_convert("UTC")
    keep = DA_FORECASTS + RT_CONTEMP + [SI_LAG96]
    out = {c: df[c].reindex(env_utc).to_numpy(dtype=float) for c in keep}
    out["_coverage"] = float(np.mean(~np.isnan(out[SI_COL])))
    return out


class FeatureSpace:
    """Builds gate-anchored feature matrices for forward blocks [g, L)."""

    def __init__(self, env, L, xlsx_path):
        self.env = env
        self.L = int(L)
        self.imb = np.asarray(env._imb, float)        # settled single-price imbalance (EUR/MWh) = target A
        self.dam = np.asarray(env._dam, float)
        self.idp = np.asarray(env._idp, float)
        self.cup = np.asarray(env._cup, float)
        self.cdn = np.asarray(env._cdn, float)
        self.pv_act = np.asarray(env._pv_act, float)
        self.pv_fc = np.asarray(env._pv_fc, float)

        ts = env._ts
        naive = ts.tz_localize(None) if ts.tz is not None else ts
        tod = naive.hour.values + naive.minute.values / 60.0
        dow = naive.dayofweek.values.astype(float)
        mon = naive.month.values.astype(float)

        m = load_aligned(env, xlsx_path)
        self.coverage = m["_coverage"]
        self.SI = m[SI_COL]                            # contemporaneous system imbalance (classifier target driver)

        # ---- per-step (gate-causal) registry: known D-1 ---- #
        reg = {}
        reg["dam_t"] = self.dam
        reg["cup_t"] = self.cup
        reg["cdn_t"] = self.cdn
        reg["pv_fc_t"] = self.pv_fc
        reg["tod_sin"] = np.sin(2 * np.pi * tod / 24.0)
        reg["tod_cos"] = np.cos(2 * np.pi * tod / 24.0)
        reg["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
        reg["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
        reg["month_sin"] = np.sin(2 * np.pi * mon / 12.0)
        reg["month_cos"] = np.cos(2 * np.pi * mon / 12.0)
        for c in DA_FORECASTS:
            reg[c] = m[c]
        # net-load forecast proxy (per-step, known D-1)
        reg["netload_fc"] = m["Load_Forecast_GR"] - m["Agg_Gen_Forecast_GR"]
        reg["res_total_fc"] = m["Solar_Forecast_GR"] + m["Wind_Forecast_GR"]
        # 24h-lagged system imbalance: gate-causal for the whole block -> per-step
        reg["SI_lag96"] = m[SI_LAG96]
        self.reg = reg
        self.perstep_names = [
            "dam_t", "cup_t", "cdn_t", "pv_fc_t",
            "tod_sin", "tod_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
        ] + DA_FORECASTS + ["netload_fc", "res_total_fc", "SI_lag96"]

        # realised columns used ONLY as >=75-min gate anchors (broadcast)
        self._anchor_src = {
            "SI": m[SI_COL], "actUp": m["activatedEnergyUp_RealTime"],
            "actDn": m["activatedEnergyDown_RealTime"], "load": m["Actual_Load_GR"],
            "solar": m["Solar_Production_RT_GR"], "wind": m["Wind_Production_RT_GR"],
        }
        self.anchor_names = [
            "a_SI", "a_actUp", "a_actDn", "a_load", "a_solar", "a_wind",
            "a_imb", "a_spread", "a_idpspread", "a_pverr", "a_imbtrail", "lead",
        ]
        self.feat_names = self.perstep_names + self.anchor_names

    # ---- gate anchors observed at g-LAG (75 min before the gate) ---- #
    def _anchors(self, day_start, g):
        G = day_start + g
        gl = G - LAG
        a = {}
        if gl >= 0:
            for k, src in self._anchor_src.items():
                a[k] = src[gl]
            a["imb"] = self.imb[gl]
            a["spread"] = self.imb[gl] - self.dam[gl]
            a["idpspread"] = self.idp[gl] - self.dam[gl]
            a["pverr"] = self.pv_act[gl] - self.pv_fc[gl]
            lo = max(0, gl - TRAIL)
            a["imbtrail"] = float(np.nanmean(self.imb[lo:gl])) if gl > lo else self.imb[gl]
        else:
            for k in list(self._anchor_src) + ["imb", "spread", "idpspread", "pverr", "imbtrail"]:
                a[k] = 0.0
        return a

    def block_features(self, day_start, g, t_end):
        """Feature matrix + absolute indices for delivery steps t in [g, t_end)."""
        a = self._anchors(day_start, g)
        ts_local = np.arange(g, t_end)
        G_t = day_start + ts_local
        n = len(ts_local)
        cols = [self.reg[name][G_t] for name in self.perstep_names]
        cols += [
            np.full(n, a["SI"]), np.full(n, a["actUp"]), np.full(n, a["actDn"]),
            np.full(n, a["load"]), np.full(n, a["solar"]), np.full(n, a["wind"]),
            np.full(n, a["imb"]), np.full(n, a["spread"]), np.full(n, a["idpspread"]),
            np.full(n, a["pverr"]), np.full(n, a["imbtrail"]),
            (ts_local - g).astype(float),
        ]
        return np.column_stack(cols), G_t

    # ---- gate-anchored sample builder over the whole horizon ---- #
    def build_samples(self, days, day_start_fn, target):
        """target: 'price' -> imb[t]; 'SI' -> contemporaneous SI[t]."""
        Xs, ys, Gs = [], [], []
        gates = [g for g in GATE_STEPS if g < self.L]
        for d in days:
            ds = int(day_start_fn(d))
            for ig, g in enumerate(gates):
                nxt = gates[ig + 1] if ig + 1 < len(gates) else self.L
                X, G_t = self.block_features(ds, g, nxt)
                Xs.append(X)
                ys.append(self.imb[G_t] if target == "price" else self.SI[G_t])
                Gs.append(G_t)
        return np.vstack(Xs), np.concatenate(ys), np.concatenate(Gs)

STEP_MIN = 15


HORIZON_MIN = 70


NATIONAL_PUBLICATION_MIN = 120


SI_LAG = 96


def latest_completed_index(gate_index: int, *, horizon_min: float = HORIZON_MIN,
                           publication_min: float = NATIONAL_PUBLICATION_MIN,
                           step_min: float = STEP_MIN) -> int:
    """Latest delivery-start index whose completed value can be observed.

    (i + 1) * dt + publication_delay <= gate * dt - forecast_horizon.
    Negative results indicate that the dataset has no eligible history.
    """
    if not all(math.isfinite(x) for x in (horizon_min, publication_min, step_min)):
        raise ValueError("Timing parameters must be finite")
    if horizon_min < 0 or publication_min < 0 or step_min <= 0:
        raise ValueError("Invalid horizon, publication delay or interval duration")
    return gate_index - math.ceil((horizon_min + publication_min + step_min) / step_min)


class AnchorTimingFeatureSpace(FeatureSpace):
    """Exp-5 feature space with conservative, gate-relative realized anchors.

    Legacy FeatureSpace and recorded experiment results are deliberately
    unchanged. The five removed anchor columns are:
        a_imb, a_spread, a_imbtrail (settled price; no historical vintages)
        a_idpspread, a_pverr (withheld until their source vintages are audited)

    The six national realized anchors use completed observations at or before
    the cutoff. The pre-shifted SI_lag96 is masked separately at each delivery
    row if the underlying observation is unavailable at the decision.
    """
    def __init__(self, env, L, xlsx_path, *, horizon_min=HORIZON_MIN,
                 national_publication_min=NATIONAL_PUBLICATION_MIN):
        super().__init__(env, L, xlsx_path)
        self.horizon_min = float(horizon_min)
        self.national_publication_min = float(national_publication_min)
        # Reject unsupported timing assumptions rather than silently using
        # row offsets on a discontinuous or naive time index.
        ts = pd.DatetimeIndex(env._ts)
        if ts.tz is None or len(ts) == 0:
            raise ValueError("Expected a nonempty timezone-aware delivery index")
        utc = ts.tz_convert("UTC")
        if not np.all((utc[1:] - utc[:-1]) == pd.Timedelta(minutes=STEP_MIN)):
            raise ValueError("Expected a contiguous UTC 15-minute grid")
        latest_completed_index(0, horizon_min=self.horizon_min,
                               publication_min=self.national_publication_min)
        self.anchor_names = ["a_" + name for name in self._anchor_src] + ["lead"]
        self.feat_names = self.perstep_names + self.anchor_names

    def _national_cutoff(self, day_start, g):
        return latest_completed_index(
            int(day_start) + int(g),
            horizon_min=self.horizon_min,
            publication_min=self.national_publication_min,
        )

    def _anchors(self, day_start, g):
        cutoff = self._national_cutoff(day_start, g)
        return {
            name: float(src[cutoff]) if 0 <= cutoff < len(src) else np.nan
            for name, src in self._anchor_src.items()
        }

    def block_features(self, day_start, g, t_end):
        """Forward delivery rows with the same decision cutoff for the block."""
        if not 0 <= g < t_end <= self.L:
            raise ValueError("Invalid delivery block")
        absolute = int(day_start) + np.arange(g, t_end)
        if absolute[0] < 0 or absolute[-1] >= len(self.imb):
            raise IndexError("Delivery block is outside the data")
        cutoff = self._national_cutoff(day_start, g)
        cols = []
        for name in self.perstep_names:
            values = np.asarray(self.reg[name][absolute], dtype=float)
            if name == "SI_lag96":
                # Workbook column is already shifted. Do not shift again.
                source_indices = absolute - SI_LAG
                eligible = (source_indices >= 0) & (source_indices <= cutoff)
                values = np.where(eligible, values, np.nan)
            cols.append(values)
        anchors = self._anchors(day_start, g)
        cols.extend(np.full(len(absolute), anchors[name])
                    for name in self._anchor_src)
        cols.append(np.arange(t_end - g, dtype=float))
        return np.column_stack(cols), absolute

CALENDAR = ("tod_sin", "tod_cos", "dow_sin", "dow_cos", "month_sin", "month_cos")


WORKBOOK_FORECASTS = tuple(
    name for name in DA_FORECASTS
    if name not in ("isHoliday", "quarter_of_day", "season")
)


class VintageFeatureSpace(AnchorTimingFeatureSpace):
    """Select only vintages eligible at the block's decision time.

    forecast_published_at: optional mapping of workbook feature name to a
    pandas Series. Its index must match env._ts (same UTC instants, same order)
    and its values must be timezone-aware publication timestamps, or NaT.
    Supply only timestamps for the actual archived vintage, not timestamps
    inferred from the delivery row. Unlisted workbook forecasts are omitted.

    Market publication metadata comes from env.info_data. Its recorded
    auction release times govern the archived price arrays; this does not
    prove those arrays match the original, unrevised release.
    """

    def __init__(self, env, L, xlsx_path, *, forecast_published_at=None, **kwargs):
        super().__init__(env, L, xlsx_path, **kwargs)
        self._delivery_ts = pd.DatetimeIndex(env._ts).tz_convert("UTC")
        self._delivery_dates = pd.DatetimeIndex(env._ts).strftime("%Y-%m-%d").to_numpy()
        self._info = getattr(env, "info_data", None)
        if self._info is None:
            raise ValueError("Stage 2 requires auction publication sidecars (env.info_data)")
        self._weather = getattr(env, "_wx", {})
        if not {"d1", "d2"}.issubset(self._weather):
            raise ValueError("Stage 2 requires the 24h and 48h fixed-lead PV forecasts")
        for lead in ("d1", "d2"):
            if len(self._weather[lead][0]) != len(self._delivery_ts):
                raise ValueError("Fixed-lead PV forecast must align to the delivery grid")
        for name in ("ida1", "ida2", "ida3"):
            if len(getattr(self._info, name)) != len(self._delivery_ts):
                raise ValueError("Auction prices must align to the delivery grid")

        self._workbook_pub = {}
        for name, series in (forecast_published_at or {}).items():
            if name not in WORKBOOK_FORECASTS:
                raise ValueError(f"Unsupported workbook forecast: {name}")
            if not isinstance(series, pd.Series) or not isinstance(series.index, pd.DatetimeIndex):
                raise ValueError(f"{name}: expected Series indexed by delivery time")
            if series.index.tz is None or not series.index.tz_convert("UTC").equals(self._delivery_ts):
                raise ValueError(f"{name}: publication metadata delivery index must align exactly")
            stamps = pd.DatetimeIndex(series.array)
            if stamps.tz is None:
                raise ValueError(f"{name}: publication timestamps must be timezone-aware")
            self._workbook_pub[name] = stamps.tz_convert("UTC")

        # Keep a deterministic feature order, independent of mapping insertion order.
        self._workbook_names = [name for name in WORKBOOK_FORECASTS if name in self._workbook_pub]
        self.perstep_names = [
            "dam_t", "cup_t", "cdn_t", "id_spread_t", "pv_fc_t",
            *CALENDAR, *self._workbook_names, "SI_lag96",
        ]
        self.feat_names = self.perstep_names + self.anchor_names

    def decision_time(self, day_start, g):
        """Actual UTC decision instant, not rounded to a delivery slot."""
        return self._delivery_ts[int(day_start) + int(g)] - pd.Timedelta(minutes=self.horizon_min)

    def _market_visible(self, market, absolute, decision):
        dates = self._delivery_dates[absolute]
        out = np.zeros(len(absolute), dtype=bool)
        for day in np.unique(dates):
            when = self._info.published.get((str(day), market))
            if when is None or pd.isna(when):
                continue
            stamp = pd.Timestamp(when)
            if stamp.tz is None:
                raise ValueError(f"{market} publication timestamp for {day} is naive")
            out[dates == day] = stamp <= decision
        return out

    def _market_values(self, absolute, decision):
        dam = np.where(self._market_visible("DAM", absolute, decision),
                       self.dam[absolute], np.nan)
        reserve_visible = self._market_visible("ISP1", absolute, decision)
        cup = np.where(reserve_visible, self.cup[absolute], np.nan)
        cdn = np.where(reserve_visible, self.cdn[absolute], np.nan)
        # Later published auctions overwrite earlier prices only where a
        # finite price exists for that delivery period. No canonical _idp.
        intraday = np.full(len(absolute), np.nan)
        for market in ("IDA1", "IDA2", "IDA3"):
            values = np.asarray(getattr(self._info, market.lower()))[absolute]
            eligible = self._market_visible(market, absolute, decision) & np.isfinite(values)
            intraday = np.where(eligible, values, intraday)
        return dam, cup, cdn, intraday - dam

    def _pv_values(self, absolute, decision):
        # The env's d1/d2 Previous Runs products encode fixed 24h/48h
        # lead assumptions. Do not expose the stitched short-lead series.
        delivery = self._delivery_ts[absolute]
        out = np.full(len(absolute), np.nan)
        for lead, hours in (("d2", 48), ("d1", 24)):
            values = np.asarray(self._weather[lead][0], dtype=float)[absolute]
            eligible = (delivery - pd.Timedelta(hours=hours) <= decision) & np.isfinite(values)
            out = np.where(eligible, values, out)
        return out

    def block_features(self, day_start, g, t_end):
        if not 0 <= g < t_end <= self.L:
            raise ValueError("Invalid delivery block")
        absolute = int(day_start) + np.arange(g, t_end)
        if absolute[0] < 0 or absolute[-1] >= len(self.imb):
            raise IndexError("Delivery block is outside the data")
        decision = self.decision_time(day_start, g)
        cutoff = self._national_cutoff(day_start, g)
        cols = list(self._market_values(absolute, decision))
        cols.append(self._pv_values(absolute, decision))
        cols.extend(self.reg[name][absolute] for name in CALENDAR)
        for name in self._workbook_names:
            available = self._workbook_pub[name][absolute] <= decision
            cols.append(np.where(available, self.reg[name][absolute], np.nan))
        source = absolute - 96
        eligible = (source >= 0) & (source <= cutoff)
        cols.append(np.where(eligible, self.reg["SI_lag96"][absolute], np.nan))
        anchors = self._anchors(day_start, g)
        cols.extend(np.full(len(absolute), anchors[name]) for name in self._anchor_src)
        cols.append(np.arange(t_end - g, dtype=float))
        return np.column_stack(cols), absolute
