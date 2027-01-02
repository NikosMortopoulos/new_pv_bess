# Experiment 25 — D-1 flexibility and physically backed SIDC

This separate module compares the frozen non-RL Combined-60 teacher against
the same controller with only its existing `backed_trade` flag enabled. Synthetic
settlement, cycling penalties, forecast bank, D-1 optimizer, RT projection,
native environment and accounting remain unchanged. No new explicit SIDC
revenue term is added (that would double-count the reference settlement).

**Smoke (4 native days: 2 consecutive days per variant):**

```powershell
python -m unittest combined60.exp25.test_audit -v
python -m combined60.exp25 --data outputs/exp20_values --out outputs/exp25_smoke --smoke --reference outputs/exp23_dev/daily.csv
```

**Development (24 native days across both variants):**

```powershell
python -m combined60.exp25 --data outputs/exp20_values --out outputs/exp25_dev --reference outputs/exp23_dev/daily.csv
```

Restore after interruption with the same arguments plus `--resume`. Checkpoints
are committed after each matched two-day block (both variants). An interrupted
block is rerun. `--max-blocks N` limits newly completed matched blocks.
A new run requires a new output directory.

## Outputs

- `daily.csv`, `summary.csv` / JSON, `paired_block_delta.csv` (differences in
  two-day sums, backed minus teacher), `parity.json` (teacher vs Exp23).
- Each day: native traces and settlement diagnostics, `d1_plan.csv` (actual
  nominal D-1 PV forecast, price input, dispatch and SOC trajectory),
  `gate_flexibility.csv` (actual trading, forecast backing and offline D-1
  flexibility bounds), `speculation.csv` where successful audit solves exist.
- `native_sidc_rejected` counts backing-solve rejection and zero-trade
  recovery. Planned exact backing is not a guarantee of zero realized imbalance.
  Inspect solve failures and no-trade recovery separately.

## Nominal LP flexibility diagnostic

The audit runs **after** each native day, holding the original D-1 reserve
commitments fixed, requiring final stored energy at least as large as the
original plan (0.01 kWh tolerance), and reusing the original D-1 constraints
and parameter values. It never observes realized prices or uses diagnostic
answers in the policy. Only actual native gate targets are eligible. Each
transaction is constant over its delivery block.

- Isolated additional export and buyback: optimize one block, hold all other
  DAM positions unchanged.
- Joint additional export: maximize the sum of nonnegative additional
  exports over all eligible blocks at once. This does not reuse the same
  energy in each isolated maximum.
- The sum of isolated maxima is **not** simultaneously available energy.
- The objective is export volume, not profit. The D-1 LP model is nominal and
  relaxed, with no future activation uncertainty and no net commercial
  import. Its bounds are not native physical guarantees, forecasts of SIDC
  liquidity, or limits on all SIDC trading after information updates. Existing
  D-1 dispatch is allowed to be rearranged. Failed solves are marked missing.
- Both variants reset to 50% between two-day blocks and independently carry
  SOC into the second day. Their second-day D-1 plans may therefore differ.

Only development dates are used here; do not tune on confirmation dates.
The original Combined-60 Python files are not changed.
