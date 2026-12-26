"""Pure in-memory state isolation and reference parity checks."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
from fast_intraday_replay import replay_branches,assert_parity,clone,SnapshotUnavailable

class Env:
    episode_len=8
    def __init__(self):
        self.plant=SimpleNamespace(battery=SimpleNamespace(e_max_kwh=100.))
        self.battery=SimpleNamespace(soc=.5)
    def reset(self,options):
        self.t=0;self.battery.soc=options["soc_init"]
        self.rng=np.random.default_rng(options["activation_seed"])
        self.position=np.zeros(self.episode_len)
        return self._get_obs(),{}
    def _get_obs(self):return {"physical":np.array([self.battery.soc]),"action_mask":np.array([float(self.t==0),1.,1.])}
    def step(self,action):
        noise=float(self.rng.normal(0,.01));self.position[self.t]=action
        self.battery.soc=float(np.clip(self.battery.soc+action+noise,0,1))
        self.t+=1
        return self._get_obs(),float(action+noise),self.t==self.episode_len,False,dict(
            dam_eur=.01,afrr_capacity_eur=.02,imbalance_kwh=noise,
            throughput_kwh=abs(action),shortfall_mwh=0.,scheduled_position_kw=action)
class UncopyableSolver:
    def __deepcopy__(self,memo):raise TypeError("cannot pickle DefaultSolver")
class Agent:
    def __init__(self,env):self.env=env;self.forecast_cache={}
    def reset(self):self.solve_failures=0;self.history=[];self._d1_cache=None
    def act(self,obs):
        if self.env.t==0:self._d1_cache=("compiled",UncopyableSolver(),{})
        self.history.append(self.env.t)
        self.solve_failures+=int(self.env.t%3==0)
        return .01*(1+len(self.history))-float(obs["physical"][0])*.1
def context(env,fs,agent,obs,day,t):
    return {"slot":float(t),"n_previous_actions":float(len(agent.history))}
def reference(env,fs,agent_for,day,seed,t_branch,soc,base,tail):
    a=agent_for(day,.5);a.reset()
    obs,_=env.reset(options={"day":day,"soc_init":.5,"activation_seed":seed})
    suffix=imb=through=short=0.
    for t in range(env.episode_len):
        if t==t_branch:
            before=float(obs["physical"][0]);z=context(env,fs,a,obs,day,t)
            env.battery.soc=soc;obs=env._get_obs()
        obs,reward,terminated,truncated,info=env.step(a.act(obs))
        if t<t_branch:
            assert np.isclose(env.battery.soc,base.iloc[t].soc)
        else:
            suffix+=reward-info["dam_eur"]-info["afrr_capacity_eur"]
            imb+=abs(info["imbalance_kwh"]);through+=info["throughput_kwh"];short+=info["shortfall_mwh"]
    final=env.battery.soc
    return dict(branch=dict(initial_soc=soc,observed_prebranch_soc=before,final_soc=final,
        suffix_value_eur=suffix+tail*env.plant.battery.e_max_kwh*final,
        solve_failures=a.solve_failures,realized_abs_imbalance_kwh=imb,realized_throughput_kwh=through,
        realized_shortfall_mwh=short),context=z)

def test_isolated_replays():
    e=Env();fs=object();a=Agent(e);a.reset()
    obs,_=e.reset(options={"soc_init":.5,"activation_seed":9})
    base=[]
    for _ in range(e.episode_len):
        obs,r,_,_,info=e.step(a.act(obs))
        base.append(dict(soc=e.battery.soc,reward=r,scheduled_position_kw=info["scheduled_position_kw"]))
    df=pd.DataFrame(base)
    pending=[(t,soc) for t in (2,4,6) for soc in (.05,.5,.95)]
    factory=lambda day,soc:Agent(e)
    results=list(replay_branches(e,fs,factory,0,9,pending,df,.1,context))
    assert len(results)==len(pending)
    for t,soc,b,z in results:
        assert_parity(dict(branch=b,context=z),reference(e,fs,factory,0,9,t,soc,df,.1))
    print("All 9 fast snapshots match reference, including RNG and agent counters")
def test_cache_safety():
    e=Env();fs=object();a=Agent(e);a.reset()
    obs,_=e.reset(options={"soc_init":.5,"activation_seed":9})
    a._d1_cache=("compiled",UncopyableSolver(),{})
    original=a._d1_cache
    try:
        clone(e,a,obs,fs)
    except SnapshotUnavailable:pass
    else:raise AssertionError("Cache dropped at open D1 gate")
    obs,*_=e.step(a.act(obs))
    original=a._d1_cache
    copied,branch,_=clone(e,a,obs,fs)
    assert a._d1_cache is original and branch._d1_cache is None
    assert copied is not e and branch.env is copied
    print("Non-copyable compiled D1 cache safely excluded only after commitment")

if __name__=="__main__":
    test_isolated_replays();test_cache_safety()
