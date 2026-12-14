"""Stage 1 of the Experiment 5 information audit.

This is an opt-in feature builder, not a fully validated causal controller.
It fixes realized-observation timing only. Forward forecast/auction vintage
availability remains a Stage 2 task; do not use this class as evidence that
the complete feature matrix is leak-free.

Timestamp convention: array row i is the START of a 15-minute delivery
interval. The first target at gate g is delivered at that interval's start.
For the T-70 feature contract the decision occurs 70 minutes before g.
Publication delay is measured from the END of the observation interval.
The assumed national-series delay is configurable, not a verified vintage.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from features import FeatureSpace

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
