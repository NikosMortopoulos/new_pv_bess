# Stage 2 — forecast vintages (opt-in)

`features_stage2.VintageFeatureSpace` extends the tested Stage 1 builder.
No legacy scripts, physical constraints, results or audit outputs are changed.

At every gate g the decision timestamp is delivery_start(g) - 70 minutes
(configurable through Stage 1). Publication timestamps are compared at their
exact timezone-aware instants, including decisions on the previous day.

- DAM and ISP1 capacity-price features: use the historical sidecar publication
  timestamps; unavailable or missing events yield NaN.
- ID auction spread: reconstruct from individual published IDA1/2/3 price
  arrays, taking the latest finite eligible price per delivery interval.
  Never read the canonical latest-auction _idp series as a feature.
- PV: select the newest eligible fixed-lead 24h/48h product, without reading
  stitched short-lead forecasts. Lead semantics follow the benchmark's
  Previous Runs assumptions, not independently verified issuance timestamps.
- Workbook forward forecasts: omit by default. To include one, supply its
  actual vintage's publication timestamps as a timezone-aware pandas Series
  aligned exactly to env._ts through forecast_published_at. Do not substitute
  the HEnEx auction release time for a workbook forecast's publication time
  without evidence. Derived netload/res_total features are not included yet.
- Stage 1 realized-data anchors and SI lag masks are retained.

Limitations: archived auction prices may reflect revisions after the initial
publication; national realized data still use an assumed publication delay
and final historical values. No complete point-in-time vintage set has been
verified. The conservative default removes potentially useful information
until its timing is established. This is a separate ablation, not yet a
complete model of the Manakidis information set.

Run from pv_bess/:

    python -m unittest discover -s experiment5_regime_aware -p "test_features_stage*.py" -v

These are synthetic tests. The experiment driver has not been changed to
use the new feature space yet. Before economic evaluation, verify source
metadata, model inputs and label availability, and handle the dispatch
commitment/implementation clock separately from the forecast clock.
