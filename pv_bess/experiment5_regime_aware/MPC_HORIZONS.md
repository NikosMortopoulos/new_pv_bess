# Development-only MPC horizon comparison

Run from pv_bess/:

    python -m unittest discover -s experiment5_regime_aware -p test_mpc_horizons.py -v
    python experiment5_regime_aware/run_mpc_horizons.py --case B --smoke
    python experiment5_regime_aware/run_mpc_horizons.py --case all --smoke
    python experiment5_regime_aware/run_mpc_horizons.py --case all

Individual cases A-E are supported; smoke is one day only. Each case
compares matched DAM and regime signals, same 30-minute execution interval.
A-D horizons 2/4/6/8h; E remaining day. Regime forecast trained on up to
8h of overlapping leads at 30-minute gates, not extrapolated further.
Fixed weight .75 carried over as a prespecified hypothesis from the coarse
development experiment, not optimized for this cadence. E decays with
a 2h time constant (prespecified, not tuned). All use the conservative
T-70 information filter and observed diagnostic SOC at execution.
Short horizons use a constant training-only DAM median times efficiency
and export loss conversion (EUR/kWh), plus a backward reachable terminal
energy band. The band is sufficient even with zero PV because full PV
curtailment is allowed. At midnight terminal energy is exactly initial SOC
for every case. Terminal proxy is NOT included in realized revenue.
No learned terminal value yet. No test period used. Same Jan-Jun train,
July calibration, Aug-Sep development split and label embargo as Approach A.
The simplified exact-direction MILP retains perfect PV, fixed reserve,
no activation, no auxiliaries/taper/degradation, and no commercial SIDC.
This isolates horizon effects, not deployable control. The solve-time
metric includes model construction/validation, excludes forecast fitting.
Outputs separately named by case and smoke/development mode.
