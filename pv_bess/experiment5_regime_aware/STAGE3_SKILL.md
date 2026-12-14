# Stage 3 — forecasting-only integration

Run from pv_bess/ in the existing environment:

    python -m unittest discover -s experiment5_regime_aware -p "test_*stage*.py" -v

The runner uses sibling imports like the original Experiment 5 scripts;
use the direct entry point with the installed pv_bess_gym package:

    python experiment5_regime_aware/run_stage3_skill.py --cadence all

The workbook default matches its committed data/manakidis/ location.
Use --xlsx to override if necessary. Output is written to
outputs/exp5_stage2_skill.json, separate from the legacy results.

Each of the 32-, 4- and 1-slot decision cadences is independently fitted and
evaluated on its own gate-relative features. Price methods are compared on
identical finite test support; the DAM feature must be available as of the
decision. The train-only local-slot spread climatology is a simple additional
baseline. SI terciles are statistical low/mid/high categories, not physical
settlement regimes; report calibrated probabilities against training priors.

The split is frozen, not expanding-window retraining. Training whole days
are purged unless both price and SI labels are assumed available before the
first calibration decision. Calibration days are purged unless SI labels
are assumed available before the first test decision. Default label delays:
14 days for settled price, 120 minutes for preliminary SI, after interval
completion. These are configurable assumptions, not verified historical
vintages. The price delay should be checked against actual archive release
and revision metadata. No W6 target is used.

Stage 2 remains a conservative ablation: workbook forward forecasts without
publication metadata are absent; auction revisions and realized-data
vintages are not reconstructed. Results therefore cannot certify deployment
causality or economic profitability. No LP, dispatch or RL is executed.
