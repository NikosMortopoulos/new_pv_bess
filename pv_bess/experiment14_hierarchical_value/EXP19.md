# Experiment 19 — Strictly adverse, risk-aware settlement

Experiment 16 was already used for value calibration; this is a separate
experiment based on the Experiment 18 seasonal-training branch.

## Question
Can the shared joint SIDC/RT optimizer suppress intentional settlement arbitrage
without requiring zero predicted imbalance, while still trading physical energy?

For residual d = metered export minus activation minus contracted position:
- Synthetic shortfall charge: ID + epsilon + r_short
- Synthetic surplus credit: ID - epsilon - r_long
- epsilon > 0, each r >= 0
- r = alpha * E[adverse spread] + beta * CVaR_confidence(adverse spread).

The synthetic objective is algebraically ID cash plus synthetic settlement:
ID * (meter - activation - original position) minus directional premiums.
The constants can be removed, leaving ID * meter minus the residual penalty.
This cancels the direct commercial incentive to create imbalance at fixed
physical delivery. Both directions remain strictly adverse even for negative ID
prices. It does not guarantee no avoidable imbalance across a changing
intertemporal plan.

The risk distribution is a causal empirical mixture of training-only historical
imbalance-minus-DAM spreads and visible DAM, weighted by regime probabilities.
Downside is measured relative to the same visible ID price used by the optimizer,
not absolute settlement loss; this is a proxy, not a calibrated price CDF.
CVaR uses exact weighted upper tail integration, including atoms at zero.
Native settlement, environment and actual degradation are untouched.

## Variants
- 19A_expected: existing expected-price objective with its 25 EUR/MWh risk.
- 19B_strict: epsilon only.
- 19C_mean: epsilon + expected adverse spread.
- 19D_cvar: epsilon + weighted CVaR.
- 19E_combined: epsilon + both.
- downside_no_reward: existing no-settlement-credit downside objective.
- da-opt-mpc and da-opt-id-mpc: native registered original benchmarks.

All joint variants keep the same existing RT-all current-slot minimum-tracking
guard, native feasibility recovery, original D1 planner and terminal setup.
New-trade equality backing is disabled for **all** joint variants in order
to expose pricing incentives. Reserve/physical constraints remain. Consequently
this experiment tests the effect on SIDC and future planning, not relaxing the
instantaneous RT tracking guard. The original controller comparisons are not
controlled objective ablations. Native degradation is fixed to 20 EUR/MWh;
optional extra cycling regularization is not subtracted from realized cash.

## Run (from pv_bess, Windows PowerShell)
```powershell
python experiment14_hierarchical_value/run_19.py --smoke --out outputs/exp19_smoke
python experiment14_hierarchical_value/run_19.py --three-days --out outputs/exp19_summer
python experiment14_hierarchical_value/run_19.py --seasonal --out outputs/exp19_seasonal
```

Add `--models PATH_TO_EXISTING_ALL_VALUES_OUTPUT` to use the same frozen
compatible Exp15E-style model bundle for every joint variant; no retraining.
The three gains default to 1, or supply `--gains INTRADAY MIDNIGHT FLEX`.
Without models, the common fixed/causal linear terminal proxies are used.
Model bundle provenance is checked against the protocol and workbook.
The seasonal blocks are retrospective development diagnostics (the frozen
models may have seen some blocks); not a held-out test claim.

Use `--variants 19A_expected 19B_strict 19C_mean` to reduce runtime,
`--epsilon 5 --alpha 1 --beta 0.5 --confidence 0.95` to tune in development.
Use `--resume` with the exact same arguments and output folder to skip
completed season/seed/variant blocks; interrupted blocks restart, with previous
partial traces kept. `--no-reference-audit` skips the additional gate solves
and associated speculation metrics.

## Outputs and interpretation
- rollouts.csv, summary.csv, seasonal_summary.csv, manifest.json
- native_daily.csv and native_steps_N.csv: actual native P&L, SOC, throughput,
  curtailment, settlements and feasibility.
- imbalance_risk_N.csv: causal reference prices, directional premiums, tails.
- speculation_N.csv: fixed-physical-delivery comparison and additional no-new
  trade horizon optimization at each solved SIDC gate. The audit isolates
  changes in target-block imbalance, objective and terminal inventory; it is
  diagnostic rather than proof of a controller's motivation.
- audit_profitable_added_imbalance_kwh: fixed-delivery added absolute imbalance
  on gates with a positive forecast gross settlement cash effect. This is a
  screening proxy (not a definitive classification or realized speculation P&L).
  Native baseline controllers have no equivalent internal-plan metric.
- adjusted_eur = actual realized cash + common terminal salvage times SOC change.
  Negative imbalance settlement cash is reported separately from ID-relative risk.

Use the same seeds and SOC=0.5 per block; carry SOC across consecutive days.
Check physical/reserve violations, objective feasibility, native cash,
degradation, inventory-adjusted cash, imbalance, cycling and audit together.
The audit-only expected trade cash effect uses an expected single price; it
does not measure legitimate realized arbitrage profit directly. ID spread
decomposition and actual traces are also retained for inspection.

## Tests
```powershell
python -m unittest discover -s experiment5_regime_aware -p test_synthetic_settlement.py -v
```
Includes empirical CVaR, strict dominance with signed prices, ID-relative
risk and fixed-delivery audit. A solver integration test runs when CVXPY and
the project HiGHS dependencies are present.
