import sys
from pathlib import Path
HERE = Path.cwd()
sys.path.insert(0, str(HERE))
from pv_bess_gym.benchmark.tasks import make_task_env, load_protocol, split_days
proto = load_protocol()
env = make_task_env("T1-Nominal", protocol=proto)
print("episode_len", env.episode_len, "n day_starts", len(env.day_starts))
print("soc_init", proto["episode"]["soc_init"])
tr = split_days(env, "train", proto); te = split_days(env, "test", proto)
print("train", len(tr), "test", len(te))
for a in ["_imb","_dam","_idp","_cup","_cdn","_pv_act","_pv_fc","_ts"]:
    v = getattr(env, a, None)
    print(a, type(v).__name__, getattr(v,"shape",None) or len(v))
import numpy as np
print("ts0", env._ts[0], "tz", env._ts.tz)
print("imb stats", float(np.nanmin(env._imb)), float(np.nanmax(env._imb)), float(np.nanmean(env._imb)))
