# Exp23 — Multi-discrete MPC parameter learning

This is a new experiment, leaving Exp22 and the Combined-60 teacher unchanged.

## Action grid (108 combinations)

| Field | Levels |
|---|---|
| Up reserve cap fraction of original 186.5 kW directional limit | .5, .75, 1 |
| Down reserve cap fraction | .5, .75, 1 |
| Soft D1 battery discharge budget fraction of usable kWh | .5, .75, unrestricted |
| Midnight marginal energy value (EUR/MWh) | 50, 106.26, 150, 200 |

Action 0 calls the unmodified teacher factory. Other combinations use the same
synthetic settlement, cycling regularization, proportional reserve buffer, native
settlement, feasibility recovery and RT-all guard. Reserve caps are upper limits,
not mandatory commitments. Budget excess costs 80 EUR/MWh; it is not a hard cap.
Midnight value is linear and used by D1 and midnight-ending MPC horizons, not
imposed as a target SOC.

## Training

At each daily state, roll out teacher plus two balanced exploratory parameter
combinations using identical date, initial SOC and activation seed. Pick one
branch for the continuing trajectory (50% teacher, otherwise uniform across the
sampled alternatives). Train on every branch, with its own next-day SOC and
point-in-time state. Each seven-day block starts at 50%; carry SOC within block.
No development or validation dates enter training.

Reward is the Exp22 adverse synthetic-settlement reward with fixed 25 EUR/MWh
margin, 40 EUR/MWh extra throughput cost and native failure/physical penalties.
Additionally use the **same fixed** 106.26 EUR/MWh valuation of the daily SOC
increment for every action. This telescopes over a block, so changing the
controller's own midnight coefficient cannot inflate its training reward.
Native and adjusted actual cash remain separate evaluation metrics.

Fit a shared state/action model (field main effects, curvature, pair interactions,
state-field interactions) by ridge regression, including paired target
differences. Fit horizon 1 directly without bootstrap; train horizons 2...H
backward from pooled transitions with known next states. No recursive repeated
fit of the same infinite-horizon target. Only combinations whose field-level
pairs have sufficient training visits are eligible for greedy selection;
teacher always eligible. Use a fixed 10 EUR predicted improvement threshold
(not a statistically calibrated confidence bound).

## Commands (PowerShell from pv_bess)

The --data argument is the extracted, completed original Exp20 output containing
manifest.json, not Exp21 or Exp22. Adjust path if you used a different name.

```powershell
python experiment14_hierarchical_value/run_23_parameter_rl.py --data outputs/exp20_values --out outputs/exp23_smoke --phase train --smoke
python experiment14_hierarchical_value/run_23_parameter_rl.py --data outputs/exp20_values --out outputs/exp23_smoke_dev --phase development --policy outputs/exp23_smoke/checkpoint.json --smoke
```

Plan and full training (default 84 unique days, 3 native branches per state for
252 rollouts if the original Exp20 manifest yields the same windows as Exp22):

```powershell
python experiment14_hierarchical_value/run_23_parameter_rl.py --data outputs/exp20_values --out outputs/exp23_train --phase train --plan-only
python experiment14_hierarchical_value/run_23_parameter_rl.py --data outputs/exp20_values --out outputs/exp23_train --phase train
```

Resume by appending --resume with identical experiment settings. Checkpoint is
written after each complete block; interrupted blocks are replayed. --max-episodes
can pause after a specified number of new complete blocks. --activation-seeds
can specify multiple seeds; --keep-traces retains all training step logs.
Default training saves summaries and removes individual training traces to save disk.

```powershell
python experiment14_hierarchical_value/run_23_parameter_rl.py --data outputs/exp20_values --out outputs/exp23_dev --phase development --policy outputs/exp23_train/checkpoint.json
```

Do not run confirmation until development has been analyzed and the policy and
hyperparameters are frozen. Confirmation uses untouched validation blocks.

## Outputs

- checkpoint.json: paired transitions, trajectory markers, exploration state,
  trained horizon coefficients, date plan and source/data hashes.
- daily.csv: one row per branch, includes field values, selected trajectory,
  paired reward/imbalance differences, final SOC, native accounting.
- action_support.csv: 108 combinations with visit counts and eligibility.
- paired_summary.csv: sampled action vs same-state teacher descriptive outcomes.
- fit_diagnostics.json: in-sample one-day value errors (not validation).
- Development/confirmation: summary.csv, comparison.json, native step and
  speculation audit traces. No promotion without relative safeguards.

Unit tests:
```powershell
python -m unittest discover -s experiment14_hierarchical_value -p test_parameter_rl.py -v
```

Standalone NumPy tests do not validate native solver integration. Run smoke
before full training. The value-function horizon is an experimental finite
planning horizon; it is not a proof of optimal continuing-operation policy.
