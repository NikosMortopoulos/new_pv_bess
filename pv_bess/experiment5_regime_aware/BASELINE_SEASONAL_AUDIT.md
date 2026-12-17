# Baseline seasonal decision audit

Read-only instrumentation, based on the Experiment 11 runner at commit
`6da936d184364270f3a121cc6a2feeee2f4a5030`. No original agent, simulator or
settlement implementation is modified.

## Run

From the repository's `pv_bess` directory in the existing Python environment:

```powershell
python experiment5_regime_aware/run_baseline_seasonal_audit.py --smoke
python experiment5_regime_aware/run_baseline_seasonal_audit.py --seeds 1
```

The smoke is one summer day for all six controllers with traced/untraced
action and outcome comparisons. The full experiment runs 72 daily episodes
(6 controllers × 12 dates × 1 seed), or 6,912 executed quarter-hours. Default
parity replay adds 24 untraced episodes. Add `--verify-all` to replay every
episode. Add `--seeds 10` for all original activation seeds. These runs
require the original processed market/weather dataset and publication
sidecars, journal.yaml, and the 2025 Manakidis workbook; do not substitute
the example CSVs for the processed T1 data. Use a new --out directory per run.

| Season | Default block |
| --- | --- |
| Winter | 20–22 February 2025 |
| Spring | 15–17 May 2025 |
| Summer | 1–3 August 2025 |
| Autumn | 15–17 September 2025 |

Meteorological seasons. Dates are chosen before looking at outcomes; autumn
is September to avoid the locked test period. CLI overrides:
`--winter YYYY-MM-DD`, etc.; the runner fails rather than silently skipping
a missing, incomplete or DST day. Each controller and seed starts each block
at 50% SOC. Each day's precise native final SOC initializes the next day.
Daily D-1 commitments, controller state, and seed-dependent daily activation
are reset normally. No interseason carry-over. Original joint terminal target
remains 50%, not the carried starting SOC. This is daily episode continuation,
not a new 72-hour prediction horizon or a fully continuous market simulation.

## Forecast fitting

Same estimator, signal, and PilotAgent construction as Exp11. To avoid
training on future dates, winter/spring use only pre-block dates from the
journal train split, with the most recent 14 eligible dates for calibration;
summer/autumn use the Exp11 earlier-month/July train/calibration split.
All 12 audit dates are excluded from training and calibration; 14-day
training embargo and 120-minute calibration label delay follow Exp11.
Models and terminal value are fixed throughout each 3-day block. Earlier
seasonal fits may differ from the original August fit (diagnostic, not
evidence of statistical generalization). The runner stops if training or
calibration support is insufficient. No test-period dates allowed.
Native uncertainty/publication assumptions remain unchanged.

## Outputs

- `manifest.json`: dates, seeds, commit, protocol/workbook hashes, exact
  per-season train/calibration dates, fitted spread and value, completion flag.
- `daily_metrics.csv`, `block_metrics.csv`, `total_metrics.csv`:
  market profit, inventory-adjusted supplementary profit, revenue components,
  absolute imbalance, curtailment, reserve shortfall, throughput, SOC.
  Inventory adjustment telescopes within each season, not between seasons.
- `<season>/<date>/joint_forecasts.npz`: gate-level original joint DAM,
  regime probabilities and expected spread used to construct the signal.
- `<season>/<date>/<controller>_seedN/controller_config.json`: controller
  parameters, physical configurations, joint risk and terminal value.
- `decisions.jsonl.gz`: one record per interval, full pre-action observation,
  native directional and energy limits, exact submitted action, method calls/
  returns, rule-based tracking and price bias, joint planned dispatch,
  IDs linking each solve; including fallback/clipping calls.
- `solves.jsonl.gz`: one record per attempted optimization. Source function
  and line, model inputs/locals before and after, objective sense/terms, all
  CVXPY primal variables and parameters, constraints with evaluated sides,
  inequality slack/binding flags and dual values where supplied, residual
  violation, solver status/options/time, exceptions.
- `solve_summary.csv`: compact lookup index.
- `executed_steps.csv`: native measured values, reserve activation, realized
  imbalance and settlement, cash decomposition; join on step `t`.
- `daily_metrics.json`: per-day totals and trace parity result.

Read compressed JSONL with Python:

```python
import pandas as pd
decisions = pd.read_json("decisions.jsonl.gz", lines=True)
solves = pd.read_json("solves.jsonl.gz", lines=True)
```

All solver outputs refer to the solver's approximate physics; actual
settlement is in executed_steps.csv. Null duals are unavailable, not zero.
Constraint bindings use an absolute 1e-5 tolerance in the native expression's
units. A successful solve may still have physical execution shortfalls.
The audit logs one chosen optimum; exact opportunity costs require separate
counterfactual replay. The controller/method calls are not repeated to log
them; extra battery-limit evaluations are read-only. Problem.solve wrapping
is scoped to a single serial traced episode and restored afterwards.

### Observation schema (from UnifiedPVBESSGreeceEnv._get_obs)

The physical vector has indices:
0 SOC; 1 energy kWh; 2 actual PV kW; 3 visible PV forecast kW; 4 GHI;
5 temperature; 6 wind; 7 visible DAM; 8 visible ID; 9 visible imbalance price;
10 aFRR capacity price up; 11 down; 12 activation up ratio; 13 down ratio;
14 DAM commitment; 15 ID adjustment; 16 combined schedule; 17 ID steps left;
18 block steps left; 19 time sine; 20 time cosine; 21 normalized slot;
22 committed reserve up kW; 23 committed reserve down kW.
Forecast flat array: reshape (-1,9), columns PV, GHI, temperature, DAM,
ID, imbalance, capacity up, capacity down, combined schedule.
Day-ahead context: reshape (96,8), columns PV, DAM, ID, imbalance, capacity
up, capacity down, time sine and cosine. Action mask is D1, ID, RT.

## Validation

The runner checks dates and slot counts, pairing, continuity, native
settlement identity (MeteredEpisode), and compares traced and untraced
submitted actions, per-step scalar outputs, profit and closing SOC on the
first date of every block and seed. Run with --verify-all for exhaustive
parity. Runtime validation requires the local environment and data. A smoke
run is mandatory before relying on the full audit.
