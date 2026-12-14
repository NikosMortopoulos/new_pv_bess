# Approach A: profit-tuned static blending

Run from pv_bess/ (installed package, scikit-learn, cvxpy, highspy):
    
    python -m unittest discover -s experiment5_regime_aware -p test_approach_a.py -v
    python experiment5_regime_aware/run_approach_a.py --smoke
    python experiment5_regime_aware/run_approach_a.py

The smoke run scores only two development days and is not sufficient for
weight selection. The full run searches the prespecified seven weights.
No October-December test episodes are used. Train Jan-Jun (protocol train
days only), calibrate July (protocol train days only), tune Aug-Sep,
purging labels using the prior assumed 14-day price and 120-minute SI
publication delays. The model is refitted because the original Stage 3
calibration consumed Aug-Sep. The forecast builder is the conservative
Stage 2 archive approximation; historical revisions remain unresolved.

Coarse 8h proxy gates, fixed reserve F1, identical daily starting/terminal
SOC, perfect PV diagnostic. The inner dispatch is a new simplified exact
directional MILP (no simultaneous charge/discharge or import/export);
fixed reserve headroom includes the PCC. It does NOT model activated reserve,
auxiliary load, taper, degradation, actual auction bidding or end-to-end
causal PV execution. Do not compare absolute revenues to legacy Exp-5 as
though the constraints were unchanged. Score using realized net imbalance
settlement (30-minute intervals before October, per the existing harness).
Forecast only the next applied block, using DAM for the rest of the plan.
The result is a controlled diagnostic, not a deployability claim.

Outputs in outputs/exp5_blend_smoke.json or exp5_blend_development.json;
legacy files unchanged. No RL training yet. Future RL actor can replace
the online optimization step using a feasible action parameterization;
SPO+ with an approximate RL optimization oracle would be a separate method
requiring validation of its oracle error and cannot inherit exact SPO+
guarantees automatically.
