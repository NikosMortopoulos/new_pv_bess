# Experiment 9: risk-neutral joint economic MPC

Original T1 simulator, original D1 QP and 50% per-direction maximum
reserve cap. No reserve-cap learning. Original baselines and Exp6
original_joint included in every pilot.

| Variant | PV and price | Block chance constraint | Future SIDC | Terminal |
|---|---|---|---|---|
| 9A_point | point | off | no | fixed |
| 9B_scenario | 3 paths | off | no | fixed |
| 9C_backed | 3 paths | on | no | fixed |
| 9D_future | 3 paths | on | yes | fixed |
| 9E_hgb | 3 paths | on | yes | HGB |

All 9-series variants use beta=0 and no artificial imbalance regularizer,
including on no-trade fallback. 9A and 9B deliberately allow unsupported
commercial commitments as simulation diagnostics, not deployment policies.
9C matches 8A_ev in the primary optimization; fallback regularizer differs.
Scenario MPC, chance constraint, prospective trade gates, nominal battery
and exact PCC clipping are inherited from Exp8. Its default API behavior
is retained, with optional point and no-delivery-constraint switches.

8h horizon, reoptimize every 30 min, hourly trades with 60-min gate.
Chance constraints allow 25 kWh block-net mismatch in 2 of 3 paths if
a nonzero trade is made. Not a calibrated probability or quarter-hour
delivery guarantee. Three shared open-loop dispatch paths use common
controls (not scenario-tree recourse); future activation remains zero
in the prediction model. Actual synthetic activation and native
settlement unchanged.

9E must use a NEW HGB trained on 9D_future returns, not Exp8's CVaR
teacher. Use 16 evenly spaced eligible Jan-Jun train days with 3 rollouts
per day (base, low SOC intervention, high SOC intervention) by default.
Same original embargo and July regime calibration as Exp8. Exclude the
teacher day from scenario library selection. Teacher training is offline
retrospective: regime and scenario library fitted on training history,
not online rolling-origin backtest of those training dates. No evaluation
dates used for fitting. The target remains actual suffix return less
already committed DAM/capacity (same as Exp8); HGB approximates a policy
continuation, not an optimal value or guaranteed counterfactual marginal
value. Terminal boundary context does not encode all future commitments.
Models, feature/target arrays and training logs in outputs/exp9_models;
separate artifacts and metadata check prevent accidental use of Exp8 model.
Model fingerprints cover runner sources, workbook and protocol, not every
input dataset or dependency; keep the same local dataset and environment.

Execution from pv_bess:

    python -m unittest discover -s experiment5_regime_aware -p test_exp8_joint.py -v
    python -m unittest discover -s experiment5_regime_aware -p test_exp9_neutral.py -v
    python experiment5_regime_aware/run_exp9_neutral.py --smoke --trace
    python experiment5_regime_aware/run_exp9_neutral.py --days 8 --seeds 1 --trace
    python experiment5_regime_aware/run_exp9_neutral.py --phase train-value --train-days 16 --rollouts 3
    python experiment5_regime_aware/run_exp9_neutral.py --days 8 --seeds 1 --with-learned --trace

Only after selecting and freezing on development use --split test.
--days 0 evaluates all eligible days. Fresh agents per episode as in
Exp8, not original benchmark chunk warm-start order; exact reproduction
uses run_journal.py separately.

Outputs include signed buy/sell volumes, absolute imbalance, actual
settlement decomposition pi_imb*(M-A), (pi_DA-pi_imb)*x,
(pi_ID-pi_imb)*y. The identity is checked each executed step; step
logging is optional. This is an ex-post algebraic attribution, not an
interventional causal estimate of holding dispatch fixed. Runtime logs
and paired daily comparisons include solver failures, limits, and
fallbacks. No runtime tests executed by author before commit.
