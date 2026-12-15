# Experiment 7A/B — backed SIDC hedging

No original environment, benchmark or settlement files modified. Original
five deterministic benchmarks are executed first, then 7A and 7B. Both
new controllers inherit DA-OPT-ID-MPC and override only its SIDC decision.
D-1 QP and real-time RBC remain unchanged. No RL or learned RT value.

Synthetic pilot from pv_bess/:

    python -m unittest discover -s experiment5_regime_aware -p test_exp7_hedging.py -v
    python experiment5_regime_aware/run_exp7_hedging.py --smoke
    python experiment5_regime_aware/run_exp7_hedging.py --days 8 --seeds 1

Full validation: --days 0 --seeds 10. Only after freezing design use
--split test --days 0 --seeds 10. Baselines-only can use --baseline-only.

At each hourly gate, five nearest-neighbor historical scenarios (from
25 similar forecast/price trajectories, stratified by mean imbalance
spread) project the original RBC through the target block. Scenario PV
errors, imbalance spreads and activation paths come from Jan-Jun
training excluding original held-out weeks. Current PV and activation
are observed; future delivery data are not used. Original DAM/IDA
observation proxies retained; no additional regime classifier yet.
At precommit first gate use D-1 weather errors, otherwise short-lead
errors, within original assumed 3-hour short-lead availability.
Use exact native Battery.step and Grid.apply in forecast rollouts.
Forecasts differ from actual future conditions. Historical paths are
selected by observed forecast and DAM proxy only, not realized future
values. Initial state is copied, never advanced in the live environment.

Candidates are 7 points from no trade to the mean forecast block-energy
correction of a no-new-trade rollout, clipped to commercial limits.
This is a backed hedge in expectation, not hard per-MTU delivery or
robust feasibility. Does not intentionally add sales beyond expected
surplus, nor buy back beyond expected shortfall. 7A maximizes mean
incremental predicted settlement plus common terminal inventory value.
7B uses identical candidates and forecasts and adds 25% lower-tail
CVaR at alpha .2 on incremental return versus no trade. Five scenarios
make this a coarse worst-path criterion. Terminal inventory coefficient
0.10626 EUR/kWh is the prior fixed illustrative value, not learned.
Predicted penalty uses static fallback shortfall rate; actual native
settlement applies the full original accounting. No future balancing
energy/penalty data exposed. No optimization of RT dispatch itself.

Historical activation: original seeded run overrides dataset columns.
The optional runner override replaces only activation_series, using
system-wide activated energy / (awarded capacity * .25h) as plant
utilization. Not asset-specific activation. Original benchmark remains
unchanged. No files discovered in git under BalancingEnergyProduct or
BalancingCapacityProduct, so local raw files required. Audit first:

    python experiment5_regime_aware/run_exp7_hedging.py --raw-activation data/raw/admie --activation-clock Europe/Brussels --audit-activation

Clock is EXAMPLE ONLY: confirm source STARTDATE convention for these
specific products, and energy MWh, awarded MW, quarter-hour interval
starts. Audit prints parsed headers, spacing, missing/zero-denominator
and >1 counts. It does not silently fill missing values. If raw values
are MW or non-quarter-hour, do NOT confirm units: parser needs adapting.
If ratios exceed 1, investigate denominator/unit issues before opting
into clipping; clipping is a modelling assumption, not true replay.

After verifying input, run with same raw path/clock, --confirm-units,
--baseline-only --days 8 --seeds 1; add --allow-clip only if deliberately
accepted. Then repeat without --baseline-only, same days and mode.
One historical path per day, not ten duplicated synthetic seeds.
Missing values on any selected training/evaluation day abort. Baselines
only requires coverage on evaluation days. Files output under outputs/.
No claim of genuine continuous order-book prices: original auction
price proxy and perfect acceptance retained. No full benchmark
reproduction or historical raw audit executed by author yet.
