# Experiment 11 — economically adaptive delivery tracking

Experiment 10 is lexicographically strict about every kWh of imbalance.
Experiment 11 explores a bounded tolerance for economically advantageous
deviations, without allowing an economic solve to worsen the optimal excess
beyond that band. This is a simulation hypothesis, not a declaration that
deliberate deviations are permitted by real-world market rules.

| Controller | Tracking penalty | Future SIDC proposals |
|---|---|---|
| 11A_symmetric | Fixed, same both directions | No |
| 11B_adaptive_mean | Scenario-mean forecast spread | No |
| 11C_adaptive_scenario | Each scenario's spread | No |
| 11D_adaptive_future | Each scenario's spread | Yes |

All four use the same three equally weighted historical scenarios and shared
open-loop battery actions, original D1 commitments, reserve constraints,
eight-hour window, 30-minute MPC gates, fixed terminal value, and zero CVaR.
Future aFRR is still assumed zero; current observed activation is included.
The original native settlement and baseline controllers are unchanged.
Experiment 10 uses the same solver with its strict zero-band default.

## Two-stage optimization

Signed schedule error, in kWh per 15-minute MTU:

    err[s,k] = dt * (meter[s,k] - requested_activation[k] - schedule[k])

Positive means surplus relative to schedule. Negative means shortfall.
All accepted DAM/SIDC positions remain in the schedule. Each nonzero new
trade, including a prospective trade, must meet the existing Exp10 backing
bound abs(err) <= 6.25 kWh in every predicted scenario and covered MTU.
This is a numerical/modeling tolerance, not a guarantee of zero imbalance.

1. Minimize mean total excess above the 6.25 kWh band for the full schedule:

       u[s,k] = max(abs(err[s,k]) - 6.25, 0)
       D = sum(u)/S

   No price weights appear here. If no exact in-band trajectory is feasible,
   find the minimum excess rather than declaring the already committed
   schedule infeasible solely due to PV uncertainty.
2. After a certified first-stage minimum, maximize expected native modeled
   return plus fixed continuation minus terminal penalty and soft tracking:

       s[s,k] = forecast_IMB[s,k] - visible_ID_reference[k]
       rho_pos[s,k] = rho0 + gamma * max(-s[s,k], 0)
       rho_neg[s,k] = rho0 + gamma * max( s[s,k], 0)

       C = sum(rho_pos*max(err,0) + rho_neg*max(-err,0))/(1000*S)

   11B replaces s by its scenario mean; 11A uses rho_pos=rho_neg=rho0.
   rho0=10 EUR/MWh and gamma=1 are initial exploratory settings, not fitted
   on validation data. Both coefficients always stay positive. For example,
   if ID=90 EUR/MWh and estimated IMB=150, a surplus costs 10 EUR/MWh in
   artificial tracking penalty, a shortfall 70 EUR/MWh. Reverse the spread
   and the direction penalized more strongly reverses.

   Constrain D <= first-stage optimum + 0.0001 kWh. For every closed-gate
   scenario/MTU protect abs(err) <= max(6.25, abs(first_err)) + 0.0001.
   Thus planned error is flexible inside the band, but economic optimization
   cannot increase total excess or any individual locked-slot excess above
   the band (apart from numerical tolerance). Open future slots can
   redistribute unavoidable excess; realized errors can exceed predictions.
   The price reference is the existing visible ID auction proxy, not a live
   SIDC order book or guaranteed executable quote. This is a relative-price
   tracking preference, not an exact calculation of marginal arbitrage
   benefit in every dispatch decision.

Tracking costs are INTERNAL objective terms, NOT deductions from reported
native simulator profit. Profit, physical energy, commercial spreads,
penalties and terminal inventory comparison retain their prior definitions.
Do not sum tracking costs over overlapping MPC horizons as daily costs.

If the primary solve is not certified, use the feasible delivery-only
incumbent; if the economic stage fails, restore the primary solution.
When no feasible incumbent exists, execute measurement-based schedule
tracking and no new SIDC trade. The underlying safety guard is unchanged.

## Run locally

    python -m unittest discover -s experiment5_regime_aware -p "test_exp11*.py" -v
    python -m unittest discover -s experiment5_regime_aware -p "test_exp10_delivery.py" -v
    python experiment5_regime_aware/run_exp11_adaptive.py --smoke --include-exp10 --mpc-trace
    python experiment5_regime_aware/run_exp11_adaptive.py --days 8 --seeds 1 --include-exp10 --mpc-trace

Optional --include-exp9 adds the earlier backed diagnostic variants.
--rho0 and --gamma set the exploratory weights. A non-default configuration
gets its own filename. Keep these exploratory choices on the validation
split; reserve the final test period for a frozen design. Do not select
weights on the reported one-day result alone.

In comparison with Exp10 and original_joint, prioritize inventory-adjusted
profit, absolute imbalance, realized excess beyond the band, max interval
imbalance, traded blocks outside tolerance, reserve shortfall, guard
interventions and solver status. Higher profit alone is not proof of
improvement. No new HGB is trained until the delivery policy is validated.

## Trace

The existing gate, horizon, scenarios, trades, executed steps, internal
primal-variable and delivery-constraint exports remain. The extra
adaptive_penalties.csv is keyed by gate, scenario and delivery interval and
contains forecast prices, ID reference, spread used in weight computation,
both weights, first/final signed error, excess, directional cost components
and subsequently realized imbalance. gates.csv/raw traces record the
delivery metric, primary/secondary solver diagnostics, unregularized
economic objective, tracking contribution and corrected objective
reconstruction residual. The realized columns are joined after execution.
For Exp11, delivery_min_kwh and delivery_final_kwh refer to EXCESS; compare
phase1_absolute_error_kwh and final_absolute_error_kwh for raw prediction
errors. Realized excess in the summary is summed over executed slots only.
