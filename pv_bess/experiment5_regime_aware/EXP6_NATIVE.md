# Experiment 6 — native stochastic flexibility pilot

Run from pv_bess/:

    python -m unittest discover -s experiment5_regime_aware -p test_exp6_native.py -v
    python experiment5_regime_aware/run_exp6_native.py --smoke
    python experiment5_regime_aware/run_exp6_native.py --days 8 --seeds 1

Use --risk 0 for a separability diagnostic (same controllers, no delivery
regularization). The default 25 EUR/MWh absolute expected imbalance cost
is a prespecified planning preference, NOT a real fee or settled cost.
No learned value function or RL. No test split used. Eight evenly spaced
eligible development dates by default; single activation seed. The CIs
are descriptive only on such a tiny nonconsecutive date sample.

Comparisons: original RT with blend/no SIDC; original joint DAM and blend;
mean-scenario D-1 joint blend; stochastic D-1 joint blend. Both original
registered DA-ONLY and DA-OPT-ID-MPC included. All five pilot controllers
have identical in-day model and terminal objective; shared risk applies
even with SIDC disabled. Original QP differs in D-1 modelling, so the
mean vs stochastic pair isolates scenario dispersion more cleanly than
original vs stochastic. Mean path uses the identical weighted scenario
ensemble; nonlinearities mean it is not equivalent to expected recourse.

D-1 scenario construction: forecast-conditioned nearest 24 embargoed
Jan-Jun historical days. Three strata by historical daily mean imbalance
spread, representative whole historical paths, weight by stratum size.
Historical forecast errors for PV, DAM, imbalance and auction price
remain paired with synthetic activation paths (seed 2026). Current
D-1 observations only; no current day's future outcomes. Original
native D-1 capacity-price observation retained (cleared price convention,
not genuine pre-auction bidding). Hourly D-1 approximation: one common
DAM schedule (expanded to quarter-hours) and scalar daily reserve
commitments; feasible nominal metered schedule with initial/final energy
matched, scenario paths with individual dispatch and ID corrections.
Scenario recourse knows entire selected path: optimistic two-stage
approximation, not nonanticipative multistage optimization. No scenario
revelation to actual controllers. Historical capacity prices not sampled.
Scenario activation assumed settled at scenario imbalance price; actual
settlement remains native. Explicit power and energy headroom relative
to the nominal plan reported; no reserved virtual battery. Reserve
sustain/8% buffer in D-1 (same margin as original), no hard PCC reserve
guarantee or robust feasibility certificate. Hourly aggregation may hide
within-hour extremes. D-1 forecast PV and prices use existing observation
conventions; empirical PV cap from training/current forecast, not an
exact plant rating. Mean and stochastic share all these assumptions.

In-day: hourly SIDC decision on next block after 60 min gate, joint
dispatch lookahead with actual gate constraints. Every 30 minutes RT
reoptimizes eight hours, using observed initial SOC, PV and current
activation, future activation zero. Same fixed terminal reachability
penalty and marginal inventory value as native MPC. Approximate
efficiency and taper model; exact battery/PCC execution via env.
SIDC price is original visible IDA/DAM proxy; native settlement uses
canonical auction-derived ID price, NOT genuine SIDC transaction data
or order book liquidity. The existing native weather-vintage
approximation and Stage-2 T-70 regime signal retained. Blend weight .75
fixed. Neither actual realized imbalance prices nor future actual PV
used during control. No environment or settlement files modified.

Reported: raw cash, common inventory adjustment, revenue components,
reserve/shortfall, mean headroom, ID volume, solver/guard counts,
paired economic differences. D-1 solve failures abort rather than
silently switching planner; in-day solve failures use zero base
with physical guard and zero SIDC trade, count failures. No guarantee
of better economics. Only if pilot works should we extend to a
nonanticipative scenario tree, add learned values or evaluate more days.
