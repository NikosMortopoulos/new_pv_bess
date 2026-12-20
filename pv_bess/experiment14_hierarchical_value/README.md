# Experiment 14A — cross-day opportunity value audit (Stage 0)

Offline audit only. No online controller, learned value function, or original
simulator source is changed. Based on exp13-shadow-feedback commit
983a43e161eb11581663b985651a35b802286b53.

## Research question

At midnight immediately before delivery day d, what is the future return
as a function of inherited energy E? For horizon K and boundary value lambda:

    V_d^K(E) = max sum_{j=d}^{d+K-1} native-model cash_j + lambda E_end

For a fixed causal policy replace max with that policy's return. Curves
are centered at the value at 50% initial SOC, and slopes are adjacent
value differences divided by the energy difference (EUR/kWh). Do NOT
subtract lambda E_initial from these labels; that would remove a marginal
value component. Cash, final SOC and salvage are reported separately.
A positive slope means more stored energy adds future value; a negative
slope means empty capacity adds value in this comparison.

No training or model selection on the locked October–December test set.
Here the date denotes the **first future delivery day**, not the previous
day whose terminal state we eventually optimize. One-, two-, three- and
seven-day forward windows must be consecutive and stay before October 1.
The seasonal mode uses three consecutive origins per season, which overlap
as label windows; they are not independent statistical observations.

## Teachers

- oracle-deliver: existing native benchmark relaxed perfect-foresight
  MILP, with schedule delivery (default 0 kWh tolerance per slot).
  Added terminal salvage. Constant max efficiency, free energy disposal,
  relaxed charge/discharge modes, PV curtailment and no taper. Bound applies
  to delivery-constrained policies with the same salvage, not arbitrary
  imbalance policies.
- backed-proxy: same oracle with zero free disposal, no simultaneous DC
  charge/discharge or grid import/export, no modeled shortfall or PCS
  violations. Still constant efficiency, untapered, endogenous PV
  curtailment and perfect foresight. Its solver bound is **only a bound on
  this proxy**, not on the native plant. This helps assess relaxation bias
  but is not a physical or causal certificate.
- oracle-unrestricted: optional original relaxed oracle permitting imbalance.
  This is a diagnostic only; it can benefit from unsupported commitments.
- causal-joint: unchanged original_joint (Exp6) with fixed original internal
  terminal treatment. Regime forecast is fit once per seasonal block using
  the existing seasonal causal split, excluding ALL dates in audit windows.
  Salvage is evaluated ex post, not optimized by the causal teacher.
  Models and information timing remain the benchmark's assumptions (T1
  forecast DAM precommitment; artificial D-1 timing; IDA proxy; synthetic
  activation; incomplete point-in-time vintages). No teacher oracle
  realization is passed to the causal policy.

The oracle extension mirrors the original solve function using the original
_Model builder and OracleResult instead of modifying oracle.py. A synthetic
parity test compares zero-salvage output with the original. The native
oracle replay uses OraclePlanAgent: replay is still clairvoyant and may
not meet strict delivery because the MILP relaxes native physics. It is
not an implementable policy or an upper/lower performance guarantee for
the optimal causal controller. Each native replay and each causal policy
rollout carries actual SOC across days, resets daily market/controller state,
uses the same seed/day realizations, and reports modeled-vs-native gaps.

## Run locally

From the repository's pv_bess directory, with the original project venv
activated and original processed T1 data, publication sidecars and the
2025 Manakidis workbook available. No legacy example_data market CSV fallback.

First verify mathematical tests:
```powershell
python -m unittest discover -s experiment14_hierarchical_value -p "test_*.py" -v
```

Smoke: one August origin, three SOC points, one future day, one seed:
```powershell
python experiment14_hierarchical_value/run_14a.py --out outputs/exp14a_smoke
```

If causal forecaster dependencies/data are not yet ready:
```powershell
python experiment14_hierarchical_value/run_14a.py --teachers oracle-deliver backed-proxy --out outputs/exp14a_oracle_smoke
```

Then test horizon/boundary sensitivity on a single origin (potentially slow):
```powershell
python experiment14_hierarchical_value/run_14a.py --teachers oracle-deliver backed-proxy --horizons 1 2 3 7 --salvage 0 0.10626 --soc-grid 0.05 0.25 0.5 0.75 0.95 --out outputs/exp14a_horizon
```

This last command requests 80 oracle solves plus native replay, not one
run. The default 30 s time limit per MILP can retry once at 120 s when
there is no incumbent. Review solver gaps rather than treating timed-out
incumbents as exact. For a first coarse seasonal audit, use:
```powershell
python experiment14_hierarchical_value/run_14a.py --seasonal --teachers oracle-deliver backed-proxy --horizons 1 3 --soc-grid 0.05 0.5 0.95 --out outputs/exp14a_seasonal
```

This is 144 solves plus native replay. Seasonal causal fitting may fail for
winter due to insufficient earlier eligible observations; fail explicitly
rather than fitting on future data. The summer smoke can validate the
causal pipeline independently. Use a fresh output directory for each run.
Only expand to 19 SOC grid points and multiple seeds after inspecting
the coarse curves and native relaxation gaps. No neural model is trained.

## Outputs and acceptance gate

- manifest.json: completion state, commit, protocol/data hashes, settings,
  forecast training/calibration dates, exact origin/horizon/seed/SOC grids.
- points.csv: appended/re-written after each completed point, cash, optimized
  objective, salvage, SOC, solver bound and gap, timing, physical diagnostics,
  native replay/policy outcomes and component revenues.
- curves.csv: total value relative to 50% and native replay/policy relative value.
- marginal_values.csv: adjacent finite differences plus solver uncertainty:
  for incumbents L_i and solver upper bounds U_i,
      (L_{i+1}-U_i)/deltaE <= slope <= (U_{i+1}-L_i)/deltaE.
  The sign is certified only for the corresponding model where this interval
  excludes zero; policy/replay estimates have no solver-bound interval.
- per-point oracle_plan.npz: oracle commitments, dispatch, SOC, curtailment,
  disposal, imbalance, modeled limit violations and mode-overlap diagnostics.
- per-point native_daily.csv/native_steps_*.csv: executed native outcome;
  cash reconciliation checked on each day, plus imbalance and reserve metrics.
- seasonal PNGs: curves centered at 50% and marginal slopes with solver-gap
  bands. Dotted curves denote native oracle replays.

The smoke must complete with valid settlement reconciliation, inspect
oracle solver gaps, verify zero-disposal/mode-overlap in the backed
proxy, compare native replay vs modeled value, and inspect reserve delivery.
Native results may differ from the oracle objective. Do not select labels
from unreliable solver gaps or assume the backed proxy reproduces native
physics. A future step will compare common terminal inventory or longer
salvage horizons and expand policy rollouts or refine the teacher as needed.

## Validation in development workspace

Five synthetic unit tests passed using SciPy: original oracle parity, salvage
accounting and direction, negative-price headroom, consecutive-date checks,
and marginal value/solver-bound arithmetic. A separate 96-slot synthetic
price/PV path (zero reserve prices/activation) was solved at 5%, 50%, 95%
initial SOC over 1 and 3 days with the backed proxy. All six solves had
relative MIP gaps below 0.001. This is a mathematical smoke, not native
T1 economic validation. The development workspace lacked CVXPY, Gymnasium
and the processed T1 dataset, so the end-to-end native runner still needs
local execution. No result or profit improvement is claimed.

## SOC-aligned extension (14A.1)

The first three-point smoke confounded initial energy with the joint MPC's
fixed 50% midnight SOC target. Compare two policy teachers:
- `causal-joint`: unchanged original joint MPC target (protocol 50%).
- `causal-joint-aligned`: set the soft joint MPC target to the actual SOC
  entering each delivery day, fixed for that day. No forced reset or hard
  terminal equality. The original D-1 QP and its 55% terminal target are
  unchanged in both. The resulting policy is conditioned on its daily
  starting state; this is not an oracle estimate of the optimal value.
  Both variants share forecast fits, initial SOC grids, and activation seeds.

`native_daily.csv` now logs the actual starting SOC, MPC target, terminal
error and D-1 target (where exposed). The extra
`native_inventory_adjusted_eur` reports cash plus independently valued net
inventory change, separately from the total-value label. Pooled means
over origins are also exported in mean_curves.csv and mean_marginal_values.csv.

Run a quick parity/target smoke (six one-day trajectories):
```powershell
python experiment14_hierarchical_value/run_14a.py --teachers causal-joint causal-joint-aligned --out outputs/exp14a_aligned_smoke
```

Four continuous three-day seasonal blocks, 19 initial SOCs at 5 percentage
point increments, one seed, both teacher policies (152 trajectories, 456
native delivery-day episodes):
```powershell
python experiment14_hierarchical_value/run_14a.py --seasonal --origins-per-season 1 --horizons 3 --soc-step 5 --teachers causal-joint causal-joint-aligned --out outputs/exp14a_aligned_seasonal
```

For 12 independent one-day curves instead (same number of delivery-day
episodes, but not continuous):
```powershell
python experiment14_hierarchical_value/run_14a.py --seasonal --horizons 1 --soc-step 5 --teachers causal-joint causal-joint-aligned --out outputs/exp14a_aligned_daily
```

If winter does not have enough earlier eligible training observations,
the causal runner stops rather than looking ahead. Separate runs can use
`--seasonal --seasons spring summer autumn` (new directory) or one season
at a time. The oracle teachers can still run on all seasons independently.
Before using backed-proxy as a label source, inspect the first smoke's
solver gaps and native diagnostics; increasing SOC resolution alone
does not resolve a low-quality MILP incumbent.

All six mathematical/unit tests passed, including mocked native rollout
verification that the aligned target follows actual SOC carryover on day 2
and the fixed teacher stays at 50%. End-to-end native verification
remains to be run with the actual dataset.
