# Experiment 26 — physically backed SIDC residual RL

The original Combined-60 controller is preserved. The zero-residual reference
uses its original D-1, joint SIDC/RT MPC and exact RT guard, with the Exp25
`backed_trade=True` configuration. This backed reference is **not** identical
to the original unbacked benchmark. There is no RL intervention in D-1 or RT.

At each valid hourly SIDC gate, solve the backed baseline first. The discrete
agent proposes a change in kW to its adjustment, positive meaning more net
selling (or less buying): 0, -60, -30, +30, +60. Clip to native commercial
bounds. For a nonzero change, re-solve the same MPC with the trade fixed to
the proposed volume. The existing net-position backing equality remains
active, and the predicted absolute residual on either side of the delivery
block cannot exceed the baseline by more than 0.01 kWh per side. Infeasible
or numerically unsupported candidates are rejected to the backed baseline.
If the baseline itself fails, use the original controller's no-trade fallback.
These are nominal forecast checks, not guarantees of realized delivery.

## Learning

Collect actual gate-to-gate transitions using randomized bounded exploration
(50% zero, 12.5% each alternative), over consecutive two-day train windows
with SOC carry-over. A native step learning reward is native profit minus
signed imbalance settlement, minus 50 EUR/MWh of absolute physical imbalance,
plus 0.10626 EUR/kWh times the change in stored energy. The inventory term
telescopes over the episode; native degradation and penalties remain included.
No reward for intentionally creating imbalance to profit from its price.
The MPC's original synthetic risk terms and cycling regularization are unchanged.

Train offline fitted Q iteration (Extra Trees per action, Bellman targets,
undiscounted finite two-day episode by default). State includes only the
information available to the original online controller and the backed plan
diagnostics, including the simulator's existing ID-reference information
assumption. It does not include raw imbalance-price forecasts or realized
future outcomes. Do not equate this proxy with a real executable order book.
Rare actions and locally unsupported alternatives are masked; the frozen policy
requires a predicted Q advantage above 1 EUR to deviate from zero.
This is sequential offline RL, not supervised imitation or parameter selection.

## Windows PowerShell, from pv_bess/

First run a two-day collection smoke, then train and evaluate a smoke policy:

```powershell
python -m unittest combined60.exp26.test_residual -v
python -m combined60.exp26 --phase collect --data outputs/exp20_values --out outputs/exp26_collect_smoke --smoke
python -m combined60.exp26 --phase fit --data outputs/exp26_collect_smoke --out outputs/exp26_policy_smoke --min-action-samples 2 --min-leaf 2 --rounds 3 --trees 16
python -m combined60.exp26 --phase development --data outputs/exp20_values --out outputs/exp26_dev_smoke --policy outputs/exp26_policy_smoke/policy.joblib --smoke
```

Smoke is solely for plumbing, not scientific performance. Full experiment:

```powershell
python -m combined60.exp26 --phase collect --data outputs/exp20_values --out outputs/exp26_collect
python -m combined60.exp26 --phase fit --data outputs/exp26_collect --out outputs/exp26_policy
python -m combined60.exp26 --phase development --data outputs/exp20_values --out outputs/exp26_dev --policy outputs/exp26_policy/policy.joblib
```

Collection and evaluation can resume at completed two-day block boundaries
with the same arguments plus `--resume`. Use a new output directory for a
different configuration. `--epochs` adds training repeats; `--max-blocks`
stops after N newly completed blocks. Fit requires complete collection.
Only load trusted, locally generated joblib policies. Use the same source
and Exp20 manifest as collection. Confirmation remains held out:
`--phase confirmation` instead of development after freezing selection.

## Inspect

- Collection: `transitions/*.csv` (state, proposed action, observed reward,
  next state, done), and `runs/*/day*/residual_gates.csv`.
- Fit: `fit.json` (action counts and Bellman target change), `policy.joblib`.
- Evaluation: `summary.csv`, `daily.csv`, `paired_block_delta.csv`, native
  step traces, and gate-level proposed/accepted/rejected corrections and
  realized delivery records. Teacher = backed zero-correction reference.
- Compare adjusted profit, profit excluding positive imbalance revenue,
  learning objective, absolute physical imbalance, throughput, reserve
  shortfalls, violations, rejects and speculation flags. Deploy nothing
  based only on predicted Q or training profit. A definitive gain claim
  needs held-out matched blocks and a comparison with original Combined-60.

Unit tests exercise the safety hook with a fake solver and sequential Q
learning on a synthetic MDP. Native solver integration must be tested on
the actual PV-BESS installation with the commands above.
