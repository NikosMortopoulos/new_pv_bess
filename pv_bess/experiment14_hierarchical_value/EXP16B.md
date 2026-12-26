# Experiment 16B — nonlinear decision-focused continuation values

Branch from Exp16A. Existing solver hooks default to the old linear objective.
No original value model JSON, data or settlement code is changed.

## Run

From the repository's `pv_bess` directory in the existing virtual environment:

```powershell
python experiment14_hierarchical_value/run_16b.py --models outputs/exp15e_strong_cycling --out outputs/exp16b_smoke --smoke
python experiment14_hierarchical_value/run_16b.py --models outputs/exp15e_strong_cycling --out outputs/exp16b_nonlinear --train-per-month 2 --seeds 1
```

Use a new output directory. Smoke evaluates two PWL configurations and two
linear baselines on one March two-day origin and confirms on one August origin.
The full experiment can take hours: every candidate is replayed with native
settlement on successive days.

## Method

- V1: pretrained early48h next-day value curve, with the original SOC knots,
  exact adjacent-knot graph in the D1 optimizer and the midnight terminal
  window. Nonconcavity requires binary segment indicators (HiGHS MILP).
- V2: candidate D1 plans ranked by forecast DAM+capacity cash, weighted
  predicted downstream cash, and estimated terminal inventory value, once.
  Terminal inventory is the candidate's D1 plan projection, not realized SOC.
- V3: predict the value at the MPC horizon endpoint using a projected
  feature context from the current publication vintage: sliced visible
  remaining-day forecasts, known position, estimated PV at the terminal slot;
  unknown activation and unavailable future imbalance forecast are missing.
  Never load the future-gate cache. Apply only for terminal slots 24–72, the
  training time support; otherwise retain linear teacher continuation.
  This is a causal approximation to the future gate context, not a fully
  trained terminal-context forecaster. Missing signal coverage may be
  out-of-distribution.
- Blend learned slopes with the teacher's linear marginal value. Fine-tune
  three model gains and four grouped slope shifts (low/high SOC for V1/V3),
  using a regularized coordinate sweep on March–July development origins.
  Slopes are bounded at ±0.5 EUR/kWh; preserve sign changes/nonconcavity.
- Compare unmodified teacher, frozen 16A gains, all three PWL models and
  selected PWL calibration on August/September. No Oct–Dec test outcomes
  used. March–July is in-sample for pretrained value models; neither
  August nor September is an untouched test after Exp16A.
- Common ex-post terminal inventory correction is the original 0.10626
  EUR/kWh, not any learned curve. Physical degradation cash and the strong
  extra cycling penalty, backed SIDC trades, RT tracking, original
  downside imbalance weights and reserve constraints are unchanged.

Outputs include rollout/summary CSVs, frozen parameters, solver diagnostics,
native daily and step traces and calibration records of selected candidate
plans and actual PWL curves.

## Verification

Syntax checks passed. Curve construction was checked on the actual serialized
Exp15E midnight/intraday models: zero gain gives the exact teacher linear curve;
full gain preserves bounded pretrained segment slopes; low/high shifts alter
only their respective segments. Full native MILP execution and baseline parity
must still be checked in the original environment; the runner includes the
archived teacher parity gate. No performance claim until that passes.

## Faster screening

```powershell
python experiment14_hierarchical_value/run_16b.py --models outputs/exp15e_strong_cycling --out outputs/exp16b_fast --fast
```

Fast mode uses one origin in March, May and July, evaluates five fixed PWL gain configurations, and skips the coordinate/slope search. It confirms on two disjoint origins per month in August and September by default. Use `--confirm-per-month 4` for all archived confirmation windows. This is a screening experiment, not full slope fine-tuning. All rollouts still use the full native simulator and carry SOC across consecutive days.

Concave PWL continuation curves are now optimized with an exact continuous hypograph formulation; nonconcave curves retain their original binary segment representation. This preserves the objective rather than imposing concavity.
