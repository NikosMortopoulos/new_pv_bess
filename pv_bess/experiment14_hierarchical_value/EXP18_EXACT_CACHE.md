# Exp18: audited exact-solve cache and solver profiling

No days, activation seeds, SOC knots, branch slots, market data, optimization
constraints/objectives, tolerances, solver options or settlement are changed.
Both switches are optional and compatible with existing checkpoints.

    python experiment14_hierarchical_value/run_seasonal_values.py --out outputs/exp18_seasonal --seeds 1 --branch-slots 16 32 48 64 80 --resume --reuse-prefix --workers 4 --profile-solves --cache-identical-solves

* `--profile-solves` records total CVXPY solve wall time, CVXPY compilation
  time when exposed, and backend-reported solver time when available.
  Counts accompany timing totals; a zero measurement count is NOT zero cost.
  Per-job summaries appear in the terminal and runtime_all.json (or
  runtime_inventory.json) in each job folder. These files are not training labels.
* `--cache-identical-solves` memoizes successful native solve_in_day calls
  with byte-identical complete argument bundles, including exact floating
  point SOC and forecast data. Diagnostics presence is also keyed.
  No rounding, similarity search or surrogate prediction is used. Each key
  is first solved normally, then solved normally on its first repeat. The
  decision vector, trade, objective, and all diagnostics must match exactly.
  Only the third and subsequent calls may skip the solve. Any first-repeat
  discrepancy raises a dedicated non-solver exception and stops the run.
  Cache entries are copied on read/write and bounded to 4096 per process.
  No exceptions or failed solves are cached. Cache is disabled in monthly
  prefix-reuse verification so that the original replay remains independent.

The exact-cache speedup depends entirely on repeated identical inputs. It
may be small if SOC/physical states rarely coincide; use cache hit counts
to decide whether the feature is worthwhile. The original controller
assumes a deterministic solver for repeated identical inputs. Full native
cache parity and runtime improvement still need to be observed locally;
synthetic regression tests check key isolation, diagnostic preservation,
exact audit, and rejection of different solutions. If an audit fails,
resume without --cache-identical-solves.

Do not change MILP encodings, solver tolerances, horizon or data collection
settings mid-run; even mathematically equivalent MILPs can select different
tied optima and therefore alter subsequent physical training trajectories.
