"""Probe: verify data facts for Experiment 4 before building the harness.

Checks:
  - test-day count and date range, how many fall before / on-or-after 1 Oct 2025
    (the 30-min -> 15-min settlement-interval switch);
  - whether the imbalance price is constant within 30-min pairs pre-Oct (decides
    whether the Stage-1 settlement-clock aggregation is value-neutral under
    single-price settlement);
  - the D-1 committed aFRR band (cap_up, cap_down) for a sample day;
  - the imbalance-price lag (I1) shift sanity.
No repo source modified.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from pv_bess_gym.benchmark.tasks import make_task_env, load_protocol, split_days
from pv_bess_gym.agents.day_ahead_baselines import DayAheadOnlyAgent

HERE = Path(__file__).resolve().parent
EXP1 = HERE.parent / "experiment1_flexibility_value"
if str(EXP1) not in sys.path:
    sys.path.insert(0, str(EXP1))
from flex_experiment import build_scaled_plan  # noqa: E402

SWITCH = pd.Timestamp("2025-10-01")


def main():
    proto = load_protocol()
    env = make_task_env("T1-Nominal", protocol=proto)
    soc0 = float(proto["episode"]["soc_init"])
    test_days = split_days(env, "test", proto)
    L = env.episode_len
    dt = float(env.market.dt_h)
    print(f"episode_len={L}  dt_h={dt}  n_test_days={len(test_days)}  soc0={soc0}")

    dates = [pd.Timestamp(env.day_date(d)) for d in test_days]
    pre = [d for d in test_days if pd.Timestamp(env.day_date(d)) < SWITCH]
    post = [d for d in test_days if pd.Timestamp(env.day_date(d)) >= SWITCH]
    print(f"date range: {min(dates).date()} .. {max(dates).date()}")
    print(f"pre-Oct-2025 (30-min ISP): {len(pre)} days;  on/after 1 Oct (15-min ISP): {len(post)} days")

    # Imbalance price constancy within 30-min pairs, per split.
    def pair_const_frac(days):
        eq = 0
        tot = 0
        maxdiff = 0.0
        for d in days:
            s = env.day_start_index(d)
            imb = env._imb[s:s + L]
            a = imb[0::2]
            b = imb[1::2]
            n = min(len(a), len(b))
            diff = np.abs(a[:n] - b[:n])
            eq += int(np.sum(diff < 1e-6))
            tot += n
            maxdiff = max(maxdiff, float(np.max(diff)) if n else 0.0)
        return eq / max(tot, 1), maxdiff

    if pre:
        f, md = pair_const_frac(pre)
        print(f"pre-Oct imbalance price constant within 30-min pairs: {100*f:.1f}%  (max abs diff {md:.3f} EUR/MWh)")
    if post:
        f, md = pair_const_frac(post)
        print(f"post-Oct imbalance price constant within 30-min pairs: {100*f:.1f}%  (max abs diff {md:.3f} EUR/MWh)")

    # D-1 committed aFRR band for the first few days.
    print("\nD-1 committed band (full battery, scale=1.0):")
    for d in test_days[:3]:
        env.reset(options={"day": int(d), "soc_init": soc0, "activation_seed": 0})
        obs, _ = env.reset(options={"day": int(d), "soc_init": soc0, "activation_seed": 0})
        plan = build_scaled_plan(env, obs, 1.0)
        s = env.day_start_index(d); gi = np.arange(s, s + L)
        cup = env._cup[gi]; cdn = env._cdn[gi]
        print(f"  {env.day_date(d)}: cap_up={plan['cap_up']:.1f}kW cap_down={plan['cap_down']:.1f}kW "
              f"| ISP1 price_up mean={np.mean(cup):.2f} price_down mean={np.mean(cdn):.2f} EUR/MW/h "
              f"| sched sum={np.sum(plan['schedule'])*dt:.0f}kWh")

    # Battery physical constants.
    bat = env.plant.battery
    print(f"\nbattery: e_max={bat.e_max_kwh}kWh P={bat.p_pcs_kw}kW soc[{bat.soc_min},{bat.soc_max}] "
          f"eta_nom={bat.eta_nom} self_dis/day={bat.self_discharge_per_day}")
    grid = env.plant.grid
    print(f"grid: export_cap={grid.export_cap_kw}kW import_cap={grid.import_cap_kw}kW loss={grid.loss_frac}")
    print(f"afrr_block_minutes={env.market.afrr_block_minutes}  afrr_block_steps={env.afrr_block_steps}")


if __name__ == "__main__":
    main()
