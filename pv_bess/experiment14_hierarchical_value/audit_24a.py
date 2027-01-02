"""Exp24A: offline matched counterfactual and held-month audit of Exp23."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from parameter_rl import ACTIONS, ParameterQ, TAIL

FIELDS = ["up", "down", "dam", "midnight"]
SAFETY = ["native_shortfall_mwh", "native_violation_kw_sum",
          "native_solve_failures", "native_d1_fallback"]
REWARD = "reward_eur"
PROFIT = "adjusted_cash_eur"
EXCL = "adjusted_excl_positive_eur"

def load(path, phase):
    j=json.loads((path/"checkpoint.json").read_text())
    s=j["settings"]
    if s["phase"]!=phase or s["actions"]!=ACTIONS or j["completed"]!=len(s["plan"]):
        raise ValueError(f"{path}: wrong phase, action catalogue or incomplete checkpoint")
    if s["smoke"]: raise ValueError("Use full non-smoke checkpoints")
    return j

def enrich(rows, capacity):
    d=pd.DataFrame(rows).copy()
    d[PROFIT]=d.native_cash_eur+TAIL*capacity*(d.native_final_soc-d.initial_soc)
    d[EXCL]=d[PROFIT]-d.positive_imbalance_cash_eur
    d["dam"]=d.dam.fillna("unrestricted")
    return d

def safe_mask(d, ref):
    # Training does not audit SIDC speculation; these are relative physical proxies only.
    ok=np.ones(len(d),bool)
    for k in SAFETY+["native_abs_imbalance_kwh"]:
        ok &= (d[k]<=ref[k]+1e-5).to_numpy()
    ok &= (d.native_ac_throughput_kwh<=1.05*ref.native_ac_throughput_kwh+1e-5).to_numpy()
    return ok

def paired(train, q):
    alternatives=[]; oracles=[]
    for pid,g in train.groupby("pair_id",sort=False):
        if g.action.duplicated().any() or (g.action==0).sum()!=1 or len(g)<2 or g.selected.sum()!=1:
            raise ValueError(f"Invalid matched group {pid}")
        ref=g[g.action==0].iloc[0]
        if g.date.nunique()!=1 or g.seed.nunique()!=1 or not np.allclose(g.initial_soc,ref.initial_soc,atol=1e-8,rtol=0):
            raise ValueError(f"Nonmatched group {pid}")
        if not all(np.allclose(s,ref.state,atol=1e-8,rtol=0) for s in g.state):
            raise ValueError(f"State differs in {pid}")
        g=g.copy()
        for k in [REWARD,PROFIT,EXCL,"native_abs_imbalance_kwh","native_ac_throughput_kwh"]:
            g["delta_"+k]=g[k]-ref[k]
        g["relative_physical_proxy"]=safe_mask(g,ref)
        v=q.values(ref.state,1)
        g["predicted_one_day_advantage"]=g.action.map(lambda a:float(v[a]-v[0]))
        g["changed_fields"]=g.action.map(lambda a:sum(ACTIONS[a][k]!=ACTIONS[0][k] for k in FIELDS))
        alternatives.append(g[g.action!=0])
        row=dict(pair_id=pid,date=ref.date,initial_soc=ref.initial_soc,seed=ref.seed,teacher_reward=ref[REWARD],teacher_profit=ref[PROFIT])
        for metric in [REWARD,PROFIT,EXCL]:
            for label,subset in [("sampled",g),("physical_proxy",g[g.relative_physical_proxy])]:
                best=subset.sort_values([metric,"action"],ascending=[False,True]).iloc[0]
                row[f"{label}_{metric}_gain"]=best[metric]-ref[metric]
                row[f"{label}_{metric}_action"]=int(best.action)
        oracles.append(row)
    return pd.concat(alternatives,ignore_index=True),pd.DataFrame(oracles)

def crossfit(rows, q):
    # Keep whole calendar months together, including all seeds and repeated epochs.
    # This is retrospective grouped CV, not a chronological forecasting validation.
    out=[]
    months=sorted({r["date"][:7] for r in rows})
    for month in months:
        fit=[r for r in rows if r["date"][:7]!=month]
        test=[r for r in rows if r["date"][:7]==month]
        if not fit: continue
        model=ParameterQ(q.n,q.margin,q.min_pair);model.fit(fit,1)
        support=model.supported()
        for pid,g in pd.DataFrame(test).groupby("pair_id"):
            ref=g[g.action==0].iloc[0]
            vals=model.values(ref.state,1)
            g=g.copy()
            g["actual_advantage"]=g.reward_eur-ref.reward_eur
            g["predicted_advantage"]=g.action.map(lambda a:float(vals[a]-vals[0]))
            g["supported"]=g.action.map(lambda a:bool(support[a]))
            eligible=g[g.supported].sort_values(["predicted_advantage","action"],ascending=[False,True])
            a=int(eligible.iloc[0].action) if eligible.iloc[0].predicted_advantage>model.margin else 0
            g["chosen_from_sampled"]=g.action==a
            g["held_month"]=month
            out.append(g)
    return pd.concat(out,ignore_index=True) if out else pd.DataFrame()

def development(dev, q):
    days=[];blocks=[]
    for (origin,seed),g in dev.groupby(["origin","seed"]):
        t=g[g.variant=="teacher"].sort_values("step")
        r=g[g.variant=="rl"].sort_values("step")
        if t.empty or len(t)!=len(r) or t.date.tolist()!=r.date.tolist():
            raise ValueError("Unmatched development block")
        blocks.append(dict(origin=origin,seed=seed,days=len(t),
            **{f"delta_{k}":float(r[k].sum()-t[k].sum()) for k in [REWARD,PROFIT,EXCL,"native_abs_imbalance_kwh","native_ac_throughput_kwh"]}))
        for (_,a),(_,b) in zip(t.iterrows(),r.iterrows()):
            matched=bool(np.allclose(a.state,b.state,atol=1e-5,rtol=0))
            action=int(b.action);v=q.values(b.state,int(b.horizon))
            days.append(dict(origin=origin,seed=seed,date=b.date,step=int(b.step),action=action,
                **{k:b[k] for k in FIELDS},train_visits=int(q.count[action]),
                predicted_horizon_advantage=float(v[action]-v[0]),same_initial_state=matched,
                teacher_soc=a.initial_soc,rl_soc=b.initial_soc,
                **{f"trajectory_delta_{k}":float(b[k]-a[k]) for k in [REWARD,PROFIT,EXCL,"native_abs_imbalance_kwh"]},
                matched_one_day_reward_advantage=float(b[REWARD]-a[REWARD]) if matched else None))
    return pd.DataFrame(days),pd.DataFrame(blocks)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train",type=Path,required=True)
    p.add_argument("--dev",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--capacity",type=float,default=1075.)
    args=p.parse_args()
    if args.capacity<=0: p.error("Capacity must be positive")
    t=load(args.train,"train"); d=load(args.dev,"development")
    if t["settings"]["manifest_sha256"]!=d["settings"]["manifest_sha256"] or t["settings"]["source_hashes"]!=d["settings"]["source_hashes"]:
        raise ValueError("Training/development manifest or source differs")
    if t["q"]!=d["q"]: raise ValueError("Development policy differs from training policy")
    tr=enrich(t["records"],args.capacity);dev=enrich(d["records"],args.capacity)
    if set(tr.date)&set(dev.date): raise ValueError("Training and development overlap")
    q=ParameterQ.restore(t["q"])
    alt,oracle=paired(tr,q);cv=crossfit(t["records"],q)
    dd,db=development(dev,q)
    args.out.mkdir(parents=True,exist_ok=False)
    alt=alt.drop(columns=["state","next_state"])
    alt.to_csv(args.out/"paired_alternatives.csv",index=False)
    oracle.to_csv(args.out/"sampled_oracle_by_state.csv",index=False)
    agg=dict(visits=("action","size"),mean_reward_advantage=("delta_"+REWARD,"mean"),
             mean_adjusted_profit_advantage=("delta_"+PROFIT,"mean"),
             mean_excl_positive_advantage=("delta_"+EXCL,"mean"),
             win_fraction=("delta_"+REWARD,lambda s:float((s>0).mean())),
             physical_proxy_fraction=("relative_physical_proxy","mean"))
    alt.groupby(["action"]+FIELDS,dropna=False).agg(**agg).reset_index().to_csv(args.out/"actions.csv",index=False)
    fields=[]
    for field in FIELDS:
        for scope,subset in [("all_combinations",alt),("isolated_change",alt[alt.changed_fields==1])]:
            for level,g in subset.groupby(field,dropna=False,sort=False):
                if scope=="isolated_change" and all(ACTIONS[int(a)][field]==ACTIONS[0][field] for a in g.action): continue
                fields.append(dict(field=field,level=level,scope=scope,visits=len(g),
                    mean_reward_advantage=float(g["delta_"+REWARD].mean()),
                    mean_profit_advantage=float(g["delta_"+PROFIT].mean()),
                    mean_imbalance_delta_kwh=float(g.delta_native_abs_imbalance_kwh.mean())))
    pd.DataFrame(fields).to_csv(args.out/"field_sensitivity.csv",index=False)
    dd.to_csv(args.out/"development_days.csv",index=False)
    db.to_csv(args.out/"development_blocks.csv",index=False)
    report={"training_states":len(oracle),"unique_training_dates":int(tr.date.nunique()),
        "alternative_rollouts":len(alt),"observed_alternative_actions":int(alt.action.nunique()),
        "oracle_mean_gains_eur_per_sampled_state":{k:float(oracle[k].mean()) for k in oracle if k.endswith("_gain")},
        "development_mean_adjusted_profit_delta_eur_day":float(db["delta_"+PROFIT].sum()/db.days.sum()),
        "note":"Sampled one-day oracle includes teacher and has hindsight; not a deployable policy or multi-day bound. Training physical proxy is not a speculation audit. All-combination field associations are descriptive, not isolated causal effects."}
    if not cv.empty:
        c=cv[cv.action!=0];selected=cv[cv.chosen_from_sampled]
        report["held_month_one_day"]={"advantage_mae_eur":float((c.predicted_advantage-c.actual_advantage).abs().mean()),
            "sign_accuracy":float((np.sign(c.predicted_advantage)==np.sign(c.actual_advantage)).mean()),
            "sampled_policy_mean_realized_gain_eur":float(selected.actual_advantage.mean()),
            "sampled_policy_intervention_fraction":float((selected.action!=0).mean())}
        cv[["pair_id","date","action","held_month","actual_advantage","predicted_advantage","supported","chosen_from_sampled"]].to_csv(args.out/"held_month_predictions.csv",index=False)
    (args.out/"audit.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(report,indent=2))
if __name__=="__main__":main()
