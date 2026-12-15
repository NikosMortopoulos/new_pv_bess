# Experiment 8 — risk-aware hierarchical economic MPC

All original files remain unchanged. New controller stages:
- original_joint: exact Experiment 6 comparator (original QP + 8h joint MPC).
- 8A_ev: three paired historical PV/price scenarios, expected residual profit,
  optional trades backed by empirical block-energy chance constraint.
- 8A_cvar: same scenarios/constraints plus 25% lower-tail CVaR, alpha=1/3.
- 8B_future: adds tentative future hourly trades in current horizon; only
  currently gate-eligible trade executes. Prospective prices are currently
  visible auction proxies, not future realizations. Shared open-loop base
  battery path and common trades, not adaptive scenario-tree recourse.
- 8C_hgb: replace fixed linear terminal term with HGB continuation value
  learned from causal 8B_future rollouts including future trading. Same
  reachability regularizer. Training labels are actual suffix rewards less
  already committed DAM/capacity cash, not oracle labels. Tail context is
  known at the planning gate; SOC at terminal is the supervised state
  input. Future accepted commitments spanning the terminal boundary are
  marginalized, not represented explicitly. Offline SOC interventions
  improve coverage. Models approximate a policy value, not causal marginal
  values guaranteed correct under every action.
- 8D_flex: evaluate original QP at reserve caps 30%, 40%, 50% per direction.
  Choose predicted DAM+capacity revenue plus learned residual adjusted
  return of 8C_hgb. Supervised HGB trained on matched causal downstream
  rollouts on separate historical days. Finite symmetric reserve-cap search,
  not full time-varying allocation or global stochastic optimum.

Scenario uncertainty: three nearest historical PV/spread representatives,
price deviations centered on same regime-informed mean as Experiment 6.
Forecast selection uses only visible inputs. Future activation remains zero
in MPC predictions as in original_joint; actual native synthetic activation
unchanged. No additional robust reserve sustain/PCC-delivery guarantees.
Empirical chance constraint: if trade nonzero, absolute block-net mismatch
<=25 kWh in at least 2 of 3 paths. A no-trade action is exempt (existing
commitments may be infeasible). Not a calibrated 66.7% out-of-sample guarantee,
not per-quarter-hour exact delivery. No arbitrary EUR/MWh risk charge.
CVaR is on forecast residual settlement net of committed positions.
Shared q restricts scenario adaptability; all scenarios have same observed
current activation. HIGHS time limit 30s; feasible incumbents only with
constraint checks; fallback to no-trade nominal economic RT, counted.
Original model's point forecasts and price proxy remain approximations.

Training is retrospective on pre-validation historical data. Fixed regime
forecaster is fit using the same Jan-Jun and July calibration as Exp6;
teacher rollouts on those past dates are offline labels, not out-of-sample
performance. No test-period fitting. Historical scenario library can include
training teacher day (offline only); do not interpret training performance
as causal out-of-sample evidence. Evaluation scenarios always predate dev/test.
Training phases separate first and second halves of eligible Jan-Jun dates.
16 days and two rollouts are deliberately small pilot defaults; increase
coverage before treating models as reliable. Do not mix model artifacts from
different runs/configurations. No historical-activation replay in this runner
yet; validate the original activation audit first.

Run in pv_bess:

    python -m unittest discover -s experiment5_regime_aware -p test_exp8_joint.py -v
    python experiment5_regime_aware/run_exp8_joint.py --smoke
    python experiment5_regime_aware/run_exp8_joint.py --days 8 --seeds 1

Only proceed after inspecting risk/future ablations and solver fallbacks.

    python experiment5_regime_aware/run_exp8_joint.py --phase train-value --train-days 16 --rollouts 2
    python experiment5_regime_aware/run_exp8_joint.py --phase train-flex --train-days 16
    python experiment5_regime_aware/run_exp8_joint.py --days 8 --seeds 1 --with-learned

Full development --days 0 --seeds 1 or 10; freeze settings before
--split test --days 0 --seeds 10. All original baselines included,
but fresh agents per episode as in Exp6, not exact original 8-day warm-start
order; for reproduction use original run_journal.py separately.
Report raw and inventory-adjusted revenue, CVaR5, actual reserve deliverability,
reserve cap choices, failure counts. No test or full simulator run performed
by author before commit. No claim of profitability.
