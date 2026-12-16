# Experiment 9 MPC decision trace

Run from the pv_bess directory:

    python -m unittest discover -s experiment5_regime_aware -p test_mpc_decision_trace.py -v
    python experiment5_regime_aware/run_exp9_neutral.py --smoke --mpc-trace
    python experiment5_regime_aware/run_exp9_neutral.py --days 8 --seeds 1 --mpc-trace

For 9E, train the risk-neutral teacher value model and run with --with-learned:

    python experiment5_regime_aware/run_exp9_neutral.py --phase train-value --train-days 16 --rollouts 3
    python experiment5_regime_aware/run_exp9_neutral.py --days 8 --seeds 1 --with-learned --mpc-trace

Existing Experiment 9 model artifacts have strict source hashes; if trained before
this change, retrain rather than bypassing that check. --mpc-trace implies --trace
and has no effect on the optimization formulation or forecasts. Trace processing
adds runtime and storage cost. Benchmark results need a real simulator smoke test.

## Output layout

Under outputs/exp9_validation_d8_s1_fixed_mpc/YYYY-MM-DD/CONTROLLER_seed0/
(or learned for --with-learned):

- executed_steps.csv: one row per actual simulator step, all controllers.
- gates.csv: one row per RiskAgent optimization attempt including failures;
  solver status, solve seconds, optional MIP gap/bound/node count, gate state,
  objective decomposition, terminal band/slack, submitted SIDC/RT action,
  safety guard, fallback status, and complete raw primal variable values
  (JSON column, CVXPY-generated names). Gate-level objective excludes fixed
  DAM, reserve capacity and activation revenue.
- horizon.csv: one row per gate × scenario × delivery slot. Includes forecast
  PV/price, DAM and SIDC price, calibrated regime probabilities (class 0/1/2
  = lower/middle/upper SI tercile), historical scenario day index,
  shared base/total battery power and SOC/energy start/end,
  activation assumption, base and proposed commercial positions,
  scenario meter/imbalance and forecast settlement. The actual_* columns are joined from the corresponding executed step after the episode; never supplied to the controller. The selected_plan_kw
  column is the plan used by the agent, including fallback when relevant.
- trades.csv: one row per gate × scenario × proposed eligible block;
  proposed signed kW/kWh/cash, bounds, binary flags, block net mismatch and
  raw tolerance margin. Positive trades sell, negative trades buy. Only
  the current gate's submitted_trade_kw can execute; confirm application
  and realized settlements in executed_steps.csv. Future proposals are
  not executed. The realized block imbalance and ID position are provided for comparison, not as the outcome of an unexecuted proposal. Margin = EPS_KWH - abs(net block mismatch); a negative
  margin is permitted for a relaxed scenario or disabled constraint.
- variables.csv: one row per scalar primal-variable entry, with CVXPY name, shape and index; includes internal MILP binaries. Names are solver-generated and gate-local, not stable across runs.
- terminal_context.csv: numeric continuation-model context feature entries by gate and index.
- scenarios.csv: per-scenario predicted return and its SIDC/imbalance/
  degradation components; equal scenario weights (point case has one).
- terminal_curve.csv: 19 HGB knots when learned continuation is used.
  The centered_value_eur is what enters the actual MILP; fixed terminal
  value is given as a slope in gates.csv. No curve at midnight.

Join by controller, date, day, activation_seed, gate_t; align prediction with
actual step using delivery_t. gate_t and delivery_t are zero-based 15-minute
slots. Horizon stops at midnight. SOC is a fraction. Blank fields mean
not applicable / unavailable, not zero. Failed/rejected solutions do not have
accepted prediction values; a fallback's dispatch plan and result are separately
marked. The full fallback optimizer internals and original benchmark/PilotAgent
optimizer internals are not instrumented by this flag. Original benchmark
controllers still have their full executed step CSV.

The shared predicted battery/SOC path assumes nominal efficiency and zero
future activation beyond observed current activation; these are predictions,
not actual future values. Scenario weights are not regime probabilities.
Solver-reported MIP gap is only written if exposed by the installed backend.
Do not interpret an unavailable gap as proof of optimality.
