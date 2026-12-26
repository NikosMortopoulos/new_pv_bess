# Exp18 runtime acceleration

Two independent opt-in runtime switches preserve the original training design:

* `--reuse-prefix`: replay one native pre-intervention trajectory per day and
  clone the environment, agent, observation, and random generators at each
  requested gate. Read-only feature space and exogenous forecast caches are
  shared. Each SOC branch still solves all its own downstream MPC decisions and
  settles through the original native environment. The original trace is
  checked during the shared prefix. All missing fast branches in the first
  newly collected origin-seed job of each month are compared against the
  original full replay, including all exported labels, diagnostics and context
  features, before additional jobs use fast replay. Audited labels are saved
  from the original implementation. Snapshot-copy errors fall back to full
  replay; numerical parity discrepancies stop the run for inspection.
* `--workers N`: run independent origin-seed jobs in Windows-compatible
  process workers. Each worker builds its own environment and feature space
  once. The parent fits the causal monthly forecast once and sends only the
  required daily forecast/risk caches. BLAS/OpenMP thread counts are limited in
  new workers to reduce oversubscription. Existing native solver settings are
  unchanged; solver-specific threading can still oversubscribe CPU resources.

These change execution strategy, not data split, SOC grids, gates, activation
seeds, MPC objective, constraints or settlement. Existing Exp18 checkpoint
files remain compatible. The parent alone writes the manifest and assembled
labels; workers write disjoint job folders. Do not start two separate commands
writing to the same output directory at once.

For the previously started one-seed / five-gate collection, interrupt the old
process first (Ctrl+C), then update your branch:

    git pull --ff-only
    python experiment14_hierarchical_value/run_seasonal_values.py --out outputs/exp18_seasonal --seeds 1 --branch-slots 16 32 48 64 80 --resume --reuse-prefix --workers 2

Optional bounded trial: append `--max-jobs 4`. Resume with the same data
parameters, but worker count and prefix option may be changed between runs.
The first new job per month with prefix reuse performs additional reference
replay checks so its timing is not representative of normal fast jobs.
If memory usage is high or the solver struggles, use one worker. On a
high-memory multi-core computer, try 4 workers after checking CPU/RAM usage.
If parity fails, resume without `--reuse-prefix`, and send the error log.
An interrupted in-flight job can resume from its completed rollout/branch
markers. During the audit, copied results are not saved before reference
verification; a partially interrupted audit may repeat some copied work.

For five gates (16,32,48,64,80) and five SOCs, V3 normally replays
25*96 = 2400 transitions per day. Prefix reuse executes
80+5*(80+64+48+32+16) = 1280 transitions per day after verification.
That is 46.7% fewer V3 transitions, or approximately 28% fewer transitions
across the entire collection, excluding verification and clone overhead.
Actual wall time depends on solver effort, deepcopy overhead, and worker
resources; no native speedup is claimed until measured.
