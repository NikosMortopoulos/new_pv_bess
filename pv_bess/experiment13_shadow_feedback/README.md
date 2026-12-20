# Experiment 13: D1 downstream sensitivity feedback (Stage 1 only)

## Status and provenance

Based on baseline-seasonal-audit. The original source and original agents are
unchanged. This is a deterministic forecast-path valuation prototype, not a
validated stochastic or adaptive recourse solution. The actual delivery-day
agent is the original Experiment 6 joint MPC (PilotAgent, original planner).
The original controller is MILP: its solver does not supply usable global LP
shadow prices. This separate LP is deliberately a surrogate.

Original D1 uses 96 DAM kW commitments and **two daily scalar** reserve offers.
Do not interpret the per-slot reserve constraint multipliers as separately
tradable reserve awards. Native T1 sees realized DAM and capacity prices
at its artificial D1 gate; actual pre-bid deployment requires a new information
protocol for both. The precommitment observation is at delivery-day slot 0,
not the previous-day market deadline. The adapter uses only the original
D1 problem parameters and frozen historical spreads, never the current day's
realized ID/imbalance, PV actual, activation, or the in-day regime cache for D1.

The earlier 1 August 2025 Experiment 12 physical opportunity audit found
419.61 EUR adjusted original joint, 433.61 EUR economic oracle and conditional
relaxed upper bound 436.72 EUR. This is one seed/day, not evidence of
consistent superiority. No seasonal result file was present in the inspected
branch. Its audit runner is reused, not assumed successful.

## Formulation

x = (s[0:96], r_up, r_down), in kW. D1 QP native objective
J0 = R_DAM + R_capacity - planned tracking/throughput/terminal/aux penalties.
We use its exact objective, parameters and constraints.

Forecast LP fixes x by equality, and fixes initial stored energy. All
dependence of Q on x therefore enters these equality right-hand sides,
including commercial position bounds, imbalance and reserve-power, taper,
and sustain constraints. The derivative of the maximized LP value equals
negative SciPy minimization equality marginals; EUR/kW for commitments,
EUR/kWh for initial energy. The initial gradient also subtracts the initial
inventory value. Capacity upper constraints' own multipliers are NOT the
commitment sensitivity.

The full-day deterministic LP jointly plans base battery power and hourly ID
trades. First hour is locked; later blocks have one trade each. It uses
nominal efficiency, aux consumption, self-discharge, reserve taper and energy
buffer, grid metering, commercial limits and signed v2 imbalance at zero
forecast activation. It has no realized future input. However, optimizing
one frozen forecast trajectory is NOT a causal policy-value rollout or
nonanticipative stochastic recourse; all forecast actions are discarded.

Q = ID cash + signed imbalance cash - mismatch penalty
    - approximate battery throughput cost - tiny mode regularizer
    + terminal inventory value - initial inventory value.
No DAM or capacity cash in Q; activation cash is zero under the zero
activation assumption. Penalty = (abs(forecast imbalance price)+160)
times absolute forecast mismatch in MWh. It is an explicit policy cost,
not a native market fee, and no signed error can create positive net
objective contribution. Inventory valuation is EUR/kWh. Actual replay uses
the original settlement only. Approximate DC throughput cost is documented
as distinct from exact native throughput (zero degradation in T1).

Pass 2 maximizes (1-alpha) J0 + alpha [R_DAM + R_capacity +
Q(x0) + g^T(x-x0)], under unchanged native D1 constraints and a per-component
trust box (30 kW DAM, 40 kW daily reserve, initial defaults). This interpolates
between native planning penalties and downstream valuation, instead of
blindly adding both terminal and throughput terms. Alpha=0 returns the
unchanged reference. Every candidate is evaluated again by the LP: reject
nonpositive actual surrogate blended gain, invalid dual checks, nonphysical
mode overlap, voluntary curtailment not represented in the native agent,
or forecast raw PCC reserve deficit. A fallback to original does not certify
physical deliverability; its reason is logged. A passing candidate is only
forecast-screened, not certified under activation or nonlinear dynamics.

The LP is a convex relaxation (charge/discharge and export/import splitting,
and flexible PV curtailment) and its local duals are valid for that surrogate,
not necessarily for the original MILP/native plant. Reserve sustain/taper
are approximate. PCC screen checks full hypothetical raw reserve headroom
only at forecast slots; it is not a robust grid/energy certificate. A kink
can give a range of valid supergradients; one-sided finite slopes must bracket
the LP dual. A tangent of concave Q is an upper support, not a profit promise.

## Forecasting and data restrictions

Use the original seasonal fit's embargoed earlier dates, excluding all audit
days. Median per-slot historical ID-minus-DAM and imbalance-minus-DAM spreads
are added to the D1 DAM reference. --dam-reference sets both to zero. ID is
the benchmark IDA auction proxy, not executable continuous-trading history.
No future noise draws/actual revision information are used. Zero activation
is a restrictive initial model; actual replay uses the native synthetic
activation seeds. The processed data and publication sidecars are required;
legacy sample CSVs contain synthetic/derived prices and are prohibited for
economic validation. The 2025 Manakidis workbook and existing in-day model
are required to run the original joint benchmark.

## Files and run

From pv_bess with the existing installed native dependencies:

    python -m unittest discover -s experiment13_shadow_feedback -p test_valuation.py -v
    python experiment13_shadow_feedback/run_stage1.py --smoke --out outputs/exp13_smoke
    python experiment13_shadow_feedback/run_stage1.py --smoke --alpha 0 --out outputs/exp13_alpha0
    python experiment13_shadow_feedback/run_stage1.py --out outputs/exp13_seasonal
    python experiment13_shadow_feedback/run_stage1.py --dam-reference --out outputs/exp13_dam_reference

Do not start seasonal runs before nominal smoke, alpha-zero parity, and
inspection of LP feasibility/relaxation diagnostics. Alpha-zero should match
original_joint actions and outcomes at identical start SOC, day and seed.
The runner retains original six baseline controllers and adds the point
feedback variant. Uses 20–22 Feb, 15–17 May, 1–3 Aug, 15–17 Sep; independent
50% SOC initialization by season/controller/seed, exact day-to-day native
SOC carryover. All dates are development diagnostics, not locked final test
(Oct–Dec). Historical spread training and in-day cache are fitted per block
and fixed within it. Inventory-adjusted cash uses same frozen EUR/kWh value
per block. Audit outputs include native executed steps, QP/MPC traces,
feedback.json with duals/slack, finite differences, forecasts, reference and
candidate vectors, predicted and revalued gain, cash component delta, gate
trade, energy, imbalance, PCC diagnostics and rejection status. Daily and
block tables retain native cash and physical metrics. Predicted revalued
Q change is not actual downstream gain; matched delivery-day realized
comparison must use original_joint with equal initial SOC (first day or
paired same-state counterfactual), and entire-block matched inventory for
subsequent days.

## Validation status

Standalone SciPy LP unit tests run in the development workspace. Native
CVXPY integration and seasonal execution are not yet exercised there: CVXPY,
Gymnasium and processed T1 data/publication files are absent. No profit
improvement is claimed. Next: run native smoke with all rejection statuses,
verify alpha-zero parity, assess forecast LP mode overlap/curtailment and
PCC screening before introducing nonzero activation. If LP gaps are material,
use a fixed-discrete-mode LP sensitivity checked via MILP finite differences
or causal rollout finite differences. Avoid interpreting surrogate values
as true policy gradients.

Stage 2: paired historical joint residual blocks (PV, ID, imbalance, activation)
with strictly past vintages and 20–50 scenarios; either nonanticipativity tree
or causal policy rollout and common random numbers for finite differences.
Do not average independent perfect-foresight scenario duals and call them
causal. Audit available activation and ID quote provenance first. Stage 3:
re-evaluated trust-region iteration; consider supporting cuts only for an
actually concave value model. Stage 4: learned sensitivities only after
validated optimization targets. Future ablations include component masks,
alpha, scenario count and information quality, plus reserve/imbalance delivery
checks and confidence intervals on untouched test blocks.

Local test results: four unittest cases passed; a separate synthetic 96-slot
forecast-path run passed all 98 commitment finite-difference brackets
(including both reserve offers), approximately 17 seconds wall time.
These are mathematical surrogate tests, not native integration tests.
