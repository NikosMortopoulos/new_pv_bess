"""Stage 2: gate-specific availability of forward market/weather forecasts.

Opt-in continuation of Stage 1. Archive values and assumed national latency
are still approximations; this is not yet a full point-in-time reconstruction.
No workbook forecast is trusted without supplied publication metadata.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from features import DA_FORECASTS
from features_stage1 import AnchorTimingFeatureSpace, STEP_MIN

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
