# Stage 1 — realized-observation timing (opt-in)

This branch preserves the original Experiment 5 files and results. The new
`AnchorTimingFeatureSpace` in `features_stage1.py` is a first correction, not
a replacement for the complete experiment driver.

## Timing contract

For an observation whose delivery interval starts at index i and ends at i+1,
and a gate whose first delivery starts at g, require:

    (i + 1) * 15 + publication_delay <= g * 15 - forecast_horizon

With H=70 min and an assumed national realized-data publication delay of
120 min after the interval end, the latest eligible source row is g-14.
The delay is a conservative approximation, not measured 2025 vintage data.
The pre-shifted SI_lag96 column is masked where its source row fails the
same inequality. Missing history remains NaN.

Settled-price anchors are omitted. Auction-price and own-PV-error anchors
are also temporarily omitted until their source vintages are audited.
Other forward predictors are unchanged pending Stage 2; they are NOT
certified causal by this change.

## Test

From the repository's `pv_bess/` directory, in the existing Python environment:

    python -m unittest discover -s experiment5_regime_aware -p test_features_stage1.py -v

These tests use synthetic data only. The original run scripts still import
the legacy FeatureSpace; no result files are changed. Do not rerun or
interpret economics as causal until Stage 2 masks/selects forward forecast
vintages and the corrected driver is wired to the new feature space.
