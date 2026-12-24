# Experiment 16A — decision-focused calibration

First closed-loop fine-tuning pass for the exact Exp15E strong-cycling teacher.
No baseline controller code or trained JSON is modified. The new runner imports the original runner and uses a subclass.

## Run (from the repository's `pv_bess` directory)

Use the existing virtual environment, original dataset/protocol, and the extracted
Exp15E result directory (must include manifest, labels and model JSONs).

PowerShell:
```powershell
python experiment14_hierarchical_value/run_16.py --models outputs/exp15e_strong_cycling --out outputs/exp16_smoke --smoke
python experiment14_hierarchical_value/run_16.py --models outputs/exp15e_strong_cycling --out outputs/exp16_calibration --seeds 1
```

If the extracted directory is elsewhere, change `--models`. Each output directory
must be new. Smoke uses one two-day origin per month, restricted gains 0 and 1.
The full run uses all four saved origins per month, the default grid
0, 0.5, 1, 1.5, and carries battery SOC across each two-day episode.

## Implementation and interpretation

- Zero gains reproduces the unmodified Exp15E teacher; on matching saved
  origins/seed/SOC it must pass archived cash, SOC, throughput and imbalance
  parity tolerances before calibration continues.
- V1: pretrained early48h model applied to next day's strictly earlier
  publication vintage. Local secant at SOC 0.5 calibrates D1 and midnight
  linear terminal reward. Not a full nonlinear value deployment.
- V2: pretrained D1 ridge model reranks reference and reduced-reserve candidate
  plans, using known DAM/capacity cash plus scaled predicted downstream cash.
  Candidates use a common terminal coefficient; fallback candidates are excluded.
  The score does not explicitly estimate candidate final SOC, which is why
  realized inventory-adjusted cash is used to tune the gain.
- V3: pretrained in-day ridge model queried at the current causal gate on its
  supported time interval. Local current-SOC marginal proxies the linear
  horizon-terminal value. This is a conservative approximation, not an exact
  projected-horizon value function; do not describe it as such.
- Three gains control the influence of the fixed pretrained coefficients.
  This is low-dimensional decision-focused calibration, not gradient training
  of every ridge coefficient. Zero switches a model off; one enables its
  unscaled effect; intermediate/extrapolated gains are allowed. Coefficients
  remain unchanged.
- Common ex-post terminal inventory correction is the original 0.10626 EUR/kWh
  times final minus initial energy, never the learned value. Only physical
  degradation is charged in reported realized cash.
- The teacher's backed-trade constraint, no imbalance reward, RT-all projection,
  downside penalties, 40 EUR/MWh extra cycling regularization and feasibility
  recovery remain active. A trial is ineligible if the recorded diagnostics
  exceed physical, planned-SIDC, reserve or RT tracking thresholds.
- Select only on August, using mean adjusted EUR/day less a configurable
  quadratic gain regularizer. September is frozen confirmation; no Oct-Dec
  realized outcomes are used. September is not an untouched test set.
  Original Exp15E used both validation months to assess prediction skill.
- Separate chronological untouched test and matched original controller comparison
  are deliberately deferred until calibration is verified.

## Outputs

`rollouts.csv` (native metrics and paired trial identifiers),
`summary.csv` (daily normalized performance), `frozen_gains.json`,
run manifest with hashes, and the native step, daily, risk and calibration traces.

## Checks

The model loading/prediction helpers were checked against the exact Exp15E
serialized prediction rows. Full native execution requires the original environment,
solver, and binary dataset; the runner includes a zero-gain parity gate.
