# Native benchmark adapter

Run from pv_bess/ with installed package and scikit-learn/CVXPY/HiGHS:

    python -m unittest discover -s experiment5_regime_aware -p test_native_mpc.py -v
    python experiment5_regime_aware/run_native_mpc.py --case B --smoke
    python experiment5_regime_aware/run_native_mpc.py --case all --smoke
    python experiment5_regime_aware/run_native_mpc.py --case all --seeds 1

Same original T1-Nominal rev1 environment and run_episode as five original
deterministic baselines. Native variants use original DayAheadOnlyAgent D-1
QP, no SIDC, and 30-min economic MPC. This is a native adaptation, NOT the
same simplified oracle-PV dispatch trajectory. Only base battery power is
sent; curtailment is automatic PCC clipping. Original weather context is
used for forecast PV (includes original assumed short-lead visibility); the
current PV, SOC and activation are observed. Stage 2 T-70 regime signal
retained as a conservative feature cutoff. Future activation unknown, zero
in the nominal prediction model; current physical guard uses the original
battery's taper and energy limits. Actual battery, reserve activation,
settlement and penalties always come from env.step. Prediction efficiency
is constant; terminal reachability is soft, not exact. Fixed 0.5 EUR/kWh
terminal deviation penalty in planning; it is not added to realized reward.
Report raw profit, final SOC, inventory-adjusted profit using the same
training-only marginal value for all controllers, shortfall and fallback
counts. Native vs DA-only isolates changing the RT layer; other baselines
have different SIDC logic. No modifications to original agents.

Development uses the same eligible Aug-Sep dates as horizon comparison.
For a frozen case selected on development, explicitly run e.g.
--case B --split test --seeds 10 (B is example, not a chosen winner).
Test already examined in previous experiments; no reselection on test.
Seed-level results CSV; paired bootstrap on daily mean deltas.
No oracle-normalised score or RL baseline yet. No perfect-PV results are
mixed into this benchmark.
