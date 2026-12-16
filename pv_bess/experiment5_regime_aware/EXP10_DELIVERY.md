# Experiment 10 — delivery-first joint SIDC–RT

Goal: derive extra profit from physical flexibility, not systematically
profitable non-delivery. Existing simulator, settlement, D1 plan, activation
seeds, regime forecasts, scenario selection, eight-hour horizon and 30-minute
gates are retained. Experiment 9 and its results are NOT changed.

| Variant | Forecast | Prospective trades |
|---|---|---|
| 10A_point | Point | No |
| 10B_scenario | Three historical scenarios | No |
| 10C_future | Three historical scenarios | Yes |

All variants use a fixed continuation value and no global CVaR.
HGB training is deferred until the delivery-first controller is validated.

## Formulation

At every gate, form the complete commercial schedule from committed DAM,
already accepted ID and new candidate trades. For every modelled scenario
and every 15-minute delivery interval in the horizon, define signed error

    err[s,k] = dt * (meter[s,k] - requested_activation[k] - schedule[k])

and nonnegative auxiliaries u >= abs(err). First minimize sum(u)/S in kWh
(no price weights), subject to battery/grid constraints and new trade backing.
Existing schedules cannot be switched off by a trade binary. If a candidate
trade is nonzero, its *complete* scheduled position must meet the 6.25 kWh
per-quarter-hour tolerance in **every** modelled scenario. This conservative
choice divides Exp9's 25 kWh hourly reference by four and does not permit a
scenario miss. It may reject beneficial partial hedges when forecasts disagree.

Only after a certified first-stage minimum is obtained, maximize expected
native energy settlement plus fixed continuation, minus terminal penalty.
Constrain second-stage average total absolute predicted error to the
first-stage optimum + 0.0001 kWh numerical tolerance. Also forbid the
economic stage from worsening individual scenario/slot mismatch for the
closed-gate prefix beyond that tolerance. Other equal-total-error allocations
can differ across the horizon; no guarantee of zero realized imbalance.
First-stage objective weights all quarters equally, not by price.

The solver will return a feasible delivery-only incumbent if the first
stage is time-limited or the economic solve fails. If no feasible solution
exists, submit zero SIDC and use current-measurement tracking with the
original directional power guard. No profit-only speculative fallback.

Scenario PV and prices are still forecasts with shared open-loop dispatch.
Future aFRR is still assumed zero and the original reserve power constraints
remain. This experiment does not add a new reserve sustain-energy envelope,
change auction-proxy settlement, or assert that all real SIDC trades fill.
No real-world guarantee of delivery is claimed.

## Run on your local repo

From pv_bess with its normal .venv:

    python -m unittest discover -s experiment5_regime_aware -p test_exp10_delivery.py -v
    python experiment5_regime_aware/run_exp10_delivery.py --smoke --include-exp9 --mpc-trace
    python experiment5_regime_aware/run_exp10_delivery.py --days 8 --seeds 1 --include-exp9 --mpc-trace

Start with the same validation day (2025-08-01). In addition to profit and
inventory-adjusted profit, compare absolute and maximum interval imbalance,
SIDC volume, traded blocks outside the 25 kWh reference, penalties, reserve
shortfall and solver diagnostics. Do not select or train HGB until these
checks pass. No final test split is used by this pilot.

--mpc-trace yields the usual gate, horizon, trade, scenario, execution and
raw-variable exports, plus delivery_constraints.csv. That file records
the first-stage and final predicted signed error in kWh for each scenario,
gate and delivery slot, whether the gate is locked, and the actual
settlement error (joined after execution). gates.csv also records primary
and secondary solver status, gap if exposed, minimum/final error, whether
the first phase was certified, and whether the economic phase was used.

The two-phase MPC is more expensive than Experiment 9. Each solve has a
30-second limit. A solver's OPTIMAL status is numerical, not a proof of
real-world feasibility. The first stage uses zero relative MIP gap and a
1e-5 absolute MIP gap target; the profit stage uses the existing 0.2% gap.
