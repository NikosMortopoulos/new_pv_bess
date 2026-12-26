# Experiment 18 — seasonal value learning

New offline 2025 seasonal-generalization protocol (not the journal's chronological
benchmark). Fit on Jan–Feb, Mar–Apr, Jun–Jul, Sep–Oct. In each of these eight
months reserve the final eligible disjoint two-day window for development.
May, Aug, Nov, Dec are held out entirely from supervised and gradient training
and from imbalance-forecast fitting/calibration. Historical published signals
may still be used as live features. No cross-month windows, no overlap, no
missing-day bridges. Skips days with no visible DAM, and reports eligible counts.

## Execution (from the pv_bess folder)

    python experiment14_hierarchical_value/run_seasonal_values.py --out outputs/exp18_plan --plan-only
    python experiment14_hierarchical_value/run_seasonal_values.py --out outputs/exp18_smoke --smoke
    python experiment14_hierarchical_value/train_17.py --models outputs/exp18_smoke --out outputs/exp18_smoke_mlp --epochs 30 --decision-epochs 10
    python experiment14_hierarchical_value/run_16b.py --models outputs/exp18_smoke_mlp/decision_focused --out outputs/exp18_smoke_eval --fixed-all

For the full collection, start with a bounded batch:

    python experiment14_hierarchical_value/run_seasonal_values.py --out outputs/exp18_seasonal --max-jobs 2
    python experiment14_hierarchical_value/run_seasonal_values.py --out outputs/exp18_seasonal --resume

Optional inventory-only phase: add --stage inventory on both initial and
resumed inventory invocations, then resume without --stage. Full uses three
activation seeds, seven V1 SOCs, reference and nine D1 variants, 12 V3 gates
per delivery day with five SOCs each. All settings except stage and max-jobs
must match on resume. --seeds 1 and/or --branch-slots 16 32 48 64 80 provide
less expensive collection setups but must be chosen at the start; use separate
output directories when changing them. Checkpoint markers are atomic; completed
rollouts and individual V3 replay branches are reused. Only a fully assembled
collection sets complete=true.

    python experiment14_hierarchical_value/train_17.py --models outputs/exp18_seasonal --out outputs/exp18_mlp
    python experiment14_hierarchical_value/run_16b.py --models outputs/exp18_mlp/supervised --out outputs/exp18_eval_supervised --fixed-all --confirm-per-month 2 --seeds 3
    python experiment14_hierarchical_value/run_16b.py --models outputs/exp18_mlp/decision_focused --out outputs/exp18_eval_dft --fixed-all --confirm-per-month 2 --seeds 3

Remove --confirm-per-month for final evaluation on all held-out origins.
Smoke is a wiring check, not a statistical validation. The native controller
is the previous fixed downside-risk teacher (physical degradation 20 EUR/MWh,
additional 40 EUR/MWh cycling penalty, existing feasibility recovery).
For early months lacking adequate embargoed history, use the visible DAM,
zero predicted imbalance spread and fixed risk penalty (documented in manifest).
Forecast fits are chronological and exclude delivery-month and development dates.
The value models train on the seasonal offline fitting months, not chronologically.

V1: two-day native cash plus common salvage, SOC carried across each two-day
window. V2: separate downstream cash from varied D1 plans, with variant/reference
comparison at 0.5 SOC. V3: same-prefix SOC interventions at actual gates, suffix
cash excluding DAM and capacity plus common salvage. V2/V3 independently replay
day two at 0.5 SOC for matched comparisons; day two is not an uninterrupted
V1-style SOC carryover experiment. DFT updates actual MLP weights via the
reduced differentiable inventory decision and matched plan-ranking loss, not
gains and not gradients through the full native MILP. Held-out native replay
is a separate test. Firmware/simulator and market data are not changed.
