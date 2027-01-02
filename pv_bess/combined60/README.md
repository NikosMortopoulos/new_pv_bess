# Combined-60 — standalone research controller

This package gathers the original non-RL **19B_combined_thr60** (Exp20 teacher)
into one folder. Historical experiment files remain untouched. Import this package
for new studies; it does not import any old experiment modules at runtime.
The shared native plant, market simulator, benchmark execution, protocol and
input datasets remain in the rest of the repository.

## Layout

- `controller.py`: sole controller factory and frozen configuration.
- `day_ahead.py`: original D-1 optimizer, configuration, and necessary inherited helpers.
- `mpc.py`: joint SIDC–RT MPC, solver formulations, orchestration, terminal hooks and dispatch fallback.
- `safety.py`: reserve-feasible RT interval, minimum-imbalance projection, synthetic settlement and risk statistics.
- `forecast_features.py`: original three feature-builder stages, workbook alignment and availability assumptions.
- `forecasting.py`: causal monthly regime fitting, calibration, settlement policy and cache assembly.
- `benchmark.py`: native rollout, cash/physical accounting, SIDC audit, checkpointing and old-teacher comparison.
- `test_parity.py`: static source parity and numerical price/risk tests.

The original D-1 LP, in-day solver and RT projection implementations are copied
without changing their function bodies; the consolidation removes historical
runner dependencies and changes imports. Some inherited fallback and alternative
solver helpers are deliberately kept so the controller's original execution path
is preserved. The sole factory uses no learned continuation model and no RL.
The 60 EUR/MWh label refers to 20 EUR/MWh native degradation plus 40 EUR/MWh
additional in-day cycling regularization. Original D-1 internal penalty settings
are also preserved (the legacy config default plus those increments).
Midnight value remains 0.10626 EUR/kWh; horizon 32 slots; reoptimization every
two slots and SIDC gates; RT protection every slot. Forecast publication
assumptions are unchanged, not independently verified actual vintages.

## Run from the pv_bess directory

Use the original completed Exp20 output containing manifest.json. The runner
checks workbook/protocol hashes and causal forecast fit dates against the manifest.
Default uses the first activation seed, exactly as Exp23.

```powershell
python -m unittest combined60.test_parity -v
python -m combined60.benchmark --data outputs/exp20_values --out outputs/combined60_smoke --smoke --reference outputs/exp23_dev/daily.csv
python -m combined60.benchmark --data outputs/exp20_values --out outputs/combined60_development --reference outputs/exp23_dev/daily.csv
```

The optional reference is the original Exp23 daily.csv; only its teacher rows
are compared. Omit --reference if unavailable. Resume by appending --resume
with identical options; --max-blocks N caps newly completed blocks.
SOC carries across the two consecutive days and resets to 50% between blocks.
The full development run should reproduce 12 teacher days, approximately
322.284 EUR/day adjusted profit, 52.053 kWh/day imbalance and 1106.769 kWh/day
AC throughput on the original environment. These are historical reference
results, not a new successful reproduction.

Outputs: daily.csv, summary.csv/json, checkpoint.json, native step and
risk/speculation traces, and parity.json if a reference was supplied.
Parity checks daily accounting and selected operational metrics; it is not
proof that every individual dispatch action matches. Inspect any discrepancy
before modifying the optimization formulation.

Confirmation uses the locked validation months only when explicitly selected
with --phase confirmation; do not use them for tuning.

## Source provenance

The original source functions are extracted from the base branch
exp24-counterfactual-audit (commit bd24b8930f31d534e2ef0f3f55379d2c172ece15).
The tests compare the extracted function/class syntax trees against the
historical sources, excluding the relocated native-rollout logger import.
Only use those source tests for the unchanged consolidation baseline;
intentional future optimization changes should have their own tests.

Native solver integration and actual replay parity require the user's full
environment and original data; neither is implied by static source tests.
