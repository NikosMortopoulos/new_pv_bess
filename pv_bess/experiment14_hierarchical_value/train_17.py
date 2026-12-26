"""Supervised MLPs and direct gradient fine-tuning on reduced decision losses."""
from __future__ import annotations
import argparse,json,shutil
from pathlib import Path
import numpy as np
import pandas as pd
from differentiable_values import (MLP,Adam,preprocess,decode_curve,curve_backward,
    decision_loss,decision_layer,rank_loss)

PRICES=np.array([-.05,0,.03,.06,.09,.12,.16,.20,.25,.30])
RHO=.00035

def read(p): return json.loads(p.read_text(encoding="utf-8"))
def write(p,x): p.write_text(json.dumps(x,indent=2,allow_nan=False),encoding="utf-8")

def data(root,name,model):
    if name=="midnight":
        d=pd.read_csv(root/"labels.csv")
        keys=["origin","split"]
        y=d.groupby(keys+["initial_soc"]).relative_value_eur.mean().unstack()
        c=pd.read_csv(root/"contexts.csv");c=c[c.context.eq("early48h")].set_index("origin")
        x=c.loc[y.index.get_level_values("origin"),model["feature_names"]]
    elif name=="intraday":
        keys=["origin","split","activation_seed","branch_slot"]
        d=pd.read_csv(root/"intraday_labels.csv")
        y=d.pivot(index=keys,columns="initial_soc",values="relative_value_eur")
        x=pd.read_csv(root/"intraday_context_labels.csv").set_index(keys).loc[y.index,model["feature_names"]]
    else:
        d=pd.read_csv(root/"d1_labels.csv")
        # Causal approximate known DAM/capacity contribution using published
        # D1 forecast summaries; exact per-slot D1 price vectors are not in labels.
        d["known_cash_approx"]=.006*sum(d[f"d1_dam_q{i}"]*d[f"schedule_q{i}"] for i in range(4))+.024*(
            d.d1_cup_mean*d.cap_up_kw+d.d1_cdn_mean*d.cap_down_kw)
        if not np.isfinite(d.known_cash_approx).all(): raise ValueError("Missing D1 cash features")
        return d[model["feature_names"]].to_numpy(float),d[["downstream_eur"]].to_numpy(float),d.reset_index(drop=True)
    y=y.reindex(columns=model["soc_knots"])
    assert not y.isna().any().any()
    return x.to_numpy(float),y.to_numpy(float),y.index.to_frame(index=False).reset_index(drop=True)

def groups_for(meta,mask):
    if "variant" not in meta: return []
    d=meta[mask & np.isclose(meta.initial_soc,.5)]
    return [g.index.to_numpy() for _,g in d.groupby(["origin","activation_seed"]) if len(g)>=2]

def fit(X,Y,meta,model,name,epochs,decision_epochs,seed):
    # July is internal tuning/early stopping only. August/September never used
    # to update any network parameters or select epochs.
    if meta.split.eq("development").any():
        train=meta.split.eq("train").to_numpy()
        dev=meta.split.eq("development").to_numpy()
    else:
        train=meta.split.eq("train").to_numpy() & (meta.origin.str.slice(5,7).astype(int).to_numpy()<7)
        dev=meta.split.eq("train").to_numpy() & ~train
    val=meta.split.eq("validation").to_numpy()
    if not train.any() or not dev.any() or not val.any(): raise ValueError("Missing chronological split")
    _,prep=preprocess(X[train]);Z,_=preprocess(X,prep)
    rng=np.random.default_rng(seed)
    curve=name!="flex"
    E=np.array(model.get("soc_knots",[]))*1075.
    net=MLP(Z.shape[1],Y.shape[1]-1 if curve else 1,rng)
    if curve:
        net.params[-1][0]=1.
        net.params[-1][1:]=.25
    def output(raw):
        return decode_curve(raw,E)[0] if curve else raw*100.
    def supervised(raw,target):
        pred=output(raw);g=2*(pred-target)/pred.size/10000.
        if curve:
            _,_,s,ref=decode_curve(raw,E)
            g=curve_backward(g,raw,s,E,ref)
        else:g*=100.
        return g
    def test(mask):
        raw,_=net.forward(Z[mask]);P=output(raw);truth=Y[mask]
        mae=np.mean(np.abs(P-truth))
        if curve:
            reg,_=decision_loss(raw,truth,E,PRICES,RHO)
        else:
            sub=meta[mask].reset_index(drop=True)
            known=sub.known_cash_approx.to_numpy()[:,None]
            reg,_=rank_loss(P+known,truth+known,groups_for(sub,np.ones(len(sub),bool)))
        return float(mae),float(reg)
    opt=Adam(net,.003);best=None;best_score=np.inf;stale=0
    ti=np.flatnonzero(train)
    for epoch in range(epochs):
        for ix in np.array_split(rng.permutation(ti),max(1,int(np.ceil(len(ti)/24)))):
            raw,hs=net.forward(Z[ix]);grad=net.backward(supervised(raw,Y[ix]),hs)
            opt.step([g+1e-4*p for g,p in zip(grad,net.params)])
        score=test(dev)[0]
        if score<best_score-1e-5:
            best_score=score;best=net.snapshot();stale=0
        else:stale+=1
        if stale>=35:break
    net.restore(best);pre=net.snapshot()
    report={}
    for k,mask in [("train",train),("development",dev),("validation",val)]:
        mae,reg=test(mask);report[("supervised",k)]=(mae,reg)
    def decision_score():
        mae,reg=test(dev)
        # Keep scale calibration relevant when value is expressed in euros.
        return reg+.15*mae
    best=net.snapshot();best_score=decision_score();opt=Adam(net,.001)
    # Mini-batch direct gradient update to every weight and bias, no value gains.
    # A small anchor regularizes toward pretrained network parameters.
    for epoch in range(decision_epochs):
        if curve:
            batches=np.array_split(rng.permutation(ti),max(1,int(np.ceil(len(ti)/24))))
            for ix in batches:
                raw,hs=net.forward(Z[ix]);_,g=decision_loss(raw,Y[ix],E,PRICES,RHO)
                grad=net.backward(g+.15*supervised(raw,Y[ix]),hs)
                opt.step([x+1e-3*(p-p0) for x,p,p0 in zip(grad,net.params,pre)])
        else:
            gg=groups_for(meta,train)
            for batch in np.array_split(rng.permutation(len(gg)),max(1,int(np.ceil(len(gg)/8)))):
                ix=np.concatenate([gg[j] for j in batch]);groups=[];k=0
                for j in batch:
                    groups.append(np.arange(k,k+len(gg[j])));k+=len(gg[j])
                raw,hs=net.forward(Z[ix]);known=meta.known_cash_approx.to_numpy()[ix,None]
                _,g=rank_loss(raw*100.+known,Y[ix]+known,groups)
                grad=net.backward(g*100.+.5*supervised(raw,Y[ix]),hs)
                opt.step([x+1e-3*(p-p0) for x,p,p0 in zip(grad,net.params,pre)])
        score=decision_score()
        if score<best_score-1e-7:best_score=score;best=net.snapshot()
    net.restore(best);fine=net.snapshot()
    for k,mask in [("train",train),("development",dev),("validation",val)]:
        mae,reg=test(mask);report[("decision_focused",k)]=(mae,reg)
    def serial(params):
        return dict(model,**prep,model_type="mlp_concave" if curve else "mlp_scalar",
                    mlp_params=[p.tolist() for p in params],energy_capacity_kwh=1075.)
    return serial(pre),serial(fine),report,float(np.sqrt(sum(np.sum((a-b)**2) for a,b in zip(pre,fine))))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--epochs",type=int,default=300)
    p.add_argument("--decision-epochs",type=int,default=100)
    p.add_argument("--seed",type=int,default=17)
    a=p.parse_args()
    if min(a.epochs,a.decision_epochs)<1:p.error("Positive epochs required")
    root=a.models;out=a.out
    manifest=read(root/"manifest.json")
    if not manifest["complete"]: raise ValueError("Complete collection before fitting")
    out.mkdir(parents=True,exist_ok=False)
    m=read(root/"models.json")
    models={"midnight":m["early48h"],"intraday":read(root/"intraday_model.json"),"flex":read(root/"d1_model.json")}
    bundles={k:{} for k in ("supervised","decision_focused")};rows=[];changes={}
    for name,model in models.items():
        X,Y,meta=data(root,name,model)
        pre,fine,report,change=fit(X,Y,meta,model,name,a.epochs,a.decision_epochs,a.seed)
        bundles["supervised"][name]=pre;bundles["decision_focused"][name]=fine;changes[name]=change
        for (stage,split),(mae,reg) in report.items():
            rows.append(dict(value=name,stage=stage,split=split,mae_eur=mae,surrogate_regret_eur=reg))
    for stage,models in bundles.items():
        folder=out/stage;folder.mkdir()
        for f in ("manifest.json","labels.csv"):shutil.copy2(root/f,folder/f)
        write(folder/"models.json",dict(m,early48h=models["midnight"]))
        write(folder/"intraday_model.json",models["intraday"])
        write(folder/"d1_model.json",models["flex"])
    pd.DataFrame(rows).to_csv(out/"metrics.csv",index=False)
    write(out/"training_manifest.json",dict(complete=True,method="reduced differentiable inventory decision and matched forecast-cash-plus-downstream ranking",seed=a.seed,epochs=a.epochs,
        decision_epochs=a.decision_epochs,training=manifest.get("train_months","March-June"),
        early_stop="Explicit disjoint development windows" if manifest.get("seasonal_protocol") else "July",
        validation=manifest.get("holdout_months","August-September"),
        test_unused=None if manifest.get("seasonal_protocol") else "October-December",
        seasonal_protocol=manifest.get("seasonal_protocol",False),
        prices_eur_kwh=PRICES.tolist(),rho=RHO,parameter_change_l2=changes))
    print(pd.DataFrame(rows).to_string(index=False),flush=True)
    print("Parameter L2 changes:",changes,flush=True)

if __name__=="__main__":main()
