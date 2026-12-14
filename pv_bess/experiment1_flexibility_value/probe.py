"""Probe: validate env API, D-1 scaled-plan build, realized-array access, f=0 accounting.
Run with the external venv python. Does NOT modify any repo source."""
from __future__ import annotations
import copy
import numpy as np

from pv_bess_gym.benchmark.tasks import make_task_env, load_protocol, split_days
from pv_bess_gym.benchmark.episodes import run_episode
from pv_bess_gym.agents.day_ahead_baselines import DayAheadOnlyAgent
from pv_bess_gym.models.settlement import eur_from_kwh

proto = load_protocol()
env = make_task_env("T1-Nominal", protocol=proto)
soc0 = float(proto["episode"]["soc_init"])
test_days = split_days(env, "test", proto)
print("n test days", len(test_days), "soc0", soc0, "dt", env.market.dt_h, "L", env.episode_len)
bat, grid = env.plant.battery, env.plant.grid
print("battery e_max", bat.e_max_kwh, "P", bat.p_pcs_kw, "soc[min,max]", bat.soc_min, bat.soc_max,
      "usable", (bat.soc_max-bat.soc_min)*bat.e_max_kwh, "loss", grid.loss_frac)


def build_scaled_plan(env, obs, scale: float):
    agent = DayAheadOnlyAgent(env)
    b = copy.copy(env.plant.battery)
    b.e_max_kwh = env.plant.battery.e_max_kwh * scale
    b.p_pcs_kw = env.plant.battery.p_pcs_kw * scale
    b.aux_kw = env.plant.battery.aux_kw * scale
    agent.battery_cfg = b
    agent.eta = float(np.clip(b.eta_nom, 0.85, 0.995))
    agent.self_discharge_factor = 1.0 - b.self_discharge_per_day * (agent.dt_hours / 24.0)
    agent.reserve_power_cap_kw = agent.config.reserve_max_fraction * b.p_pcs_kw
    agent.reserve_soc_buffer_kwh = agent.config.reserve_soc_buffer_fraction * b.e_max_kwh
    agent._d1_cache = None
    agent.reset()
    return agent._build_d1_plan(obs)


day = test_days[0]
start = env.day_start_index(day)
gi = np.arange(start, start + env.episode_len)
obs, _ = env.reset(options={"day": int(day), "soc_init": soc0, "activation_seed": 0})

for scale in (1.0, 0.8):
    plan = build_scaled_plan(env, obs, scale)
    S = np.asarray(plan["schedule"], float)
    p_plan = np.asarray(plan.get("battery_kw", np.zeros(env.episode_len)), float)
    dam = env._dam[gi]
    k = env.market.dt_h / 1000.0
    dam_rev = float(np.sum(k * dam * S))
    print(f"scale={scale}: S[sum kWh]={S.sum()*env.market.dt_h:.0f} dam_rev={dam_rev:.1f} "
          f"cap_up={plan['cap_up']:.1f} cap_down={plan['cap_down']:.1f} p_plan|sum|={np.abs(p_plan).sum():.0f}")

# DA-ONLY reference for this day (seed 0)
agent = DayAheadOnlyAgent(env)
row = run_episode(env, agent, day, 0, soc0)
print("DA-ONLY day0:", {kk: round(row[kk], 2) for kk in
      ["profit_eur", "dam_eur", "afrr_capacity_eur", "afrr_activation_eur", "imbalance_eur", "degradation_eur", "penalties_eur"]})
print("realized PV sum kWh:", float(env._pv_act[gi].sum()*env.market.dt_h))
