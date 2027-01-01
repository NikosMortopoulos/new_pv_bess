"""Portable terminal-value models for iterative improvement of Combined-60.

Training requires numpy/pandas/scikit-learn only. Runtime predicts five knots
outside the optimization problem; the native MPC retains its own constraints.
"""
from pathlib import Path
import json
import hashlib
import zipfile
import numpy as np
import pandas as pd

SOC = np.array([.05,.275,.5,.725,.95])
E = 1075.
TAIL = .10626
FEATURES = ["slots_to_midnight","tail_dam_t_mean","tail_dam_t_std","tail_dam_t_min",
    "tail_pv_fc_t_mean","tail_pv_fc_t_std","tail_known_position_mean",
    "tail_known_position_std","cap_up_kw","cap_down_kw"]
KEY = ["date","split","month","terminal_slot","activation_seed"]
A = (SOC-.5)*E
SLOPE_LIMITS = [-200.,400.] # EUR/MWh; regularize extreme extrapolation
GAIN = .5 # deliberately conservative first policy improvement
BASE = "teacher"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_data(path):
    path=Path(path)
    if path.is_dir():
        def read(n):return (path/n).read_bytes()
    else:
        z=zipfile.ZipFile(path)
        def read(n):
            names=[x for x in z.namelist() if x.rsplit("/",1)[-1]==n]
            if len(names)!=1:raise ValueError(f"Expected one {n}, found {len(names)}")
            return z.read(names[0])
    import io
    label,context,manifest=[read(n) for n in ("continuation_labels.csv","decision_contexts.csv","manifest.json")]
    if not path.is_dir():z.close()
    m=json.loads(manifest)
    if not m.get("complete"):raise ValueError("Incomplete continuation dataset")
    return pd.read_csv(io.BytesIO(label)),pd.read_csv(io.BytesIO(context)),m,hashlib.sha256(label+context+manifest).hexdigest()


def clean_data(path):
    d,c,m,digest=read_data(path)
    if d.duplicated(KEY+["initial_soc"]).any() or c.duplicated(KEY).any():raise ValueError("Duplicate curve keys")
    g=d.groupby(KEY); good=g.feasible_label.all() & (g.prefix_solve_failures.max()==0) & (g.size()==len(SOC))
    ix=good[good].index
    f=c.set_index(KEY).loc[ix]
    ys={}
    for col in ("relative_value_eur","relative_regularized_value_eur"):
        p=d.pivot(index=KEY,columns="initial_soc",values=col).loc[ix]
        if not np.allclose(p.columns.to_numpy(float),SOC) or not np.isfinite(p.values).all():raise ValueError("Unexpected SOC grid or nonfinite labels")
        if not np.allclose(p.values[:,2],0):raise ValueError("Unanchored value curve")
        ys[col]=p.values
    if not np.isfinite(f[FEATURES].values).all():raise ValueError("Missing selected causal features")
    return f,ys,m,digest


def infer(spec,z):
    x=np.array([z[k] for k in spec["features"]],float)
    if not np.isfinite(x).all():raise ValueError("Nonfinite context")
    x=(x-np.asarray(spec["mean"]))/np.asarray(spec["scale"])
    kind=spec["kind"]
    if kind=="time":
        slope=float(np.interp(float(z["slots_to_midnight"]),spec["times"],spec["slopes"]))
        y=slope*A
    elif kind=="slope":
        slope=float((x@np.asarray(spec["weights"])+np.asarray(spec["bias"])).item())/1000+TAIL
        y=slope*A
    elif kind=="pwl":
        y=x@np.asarray(spec["weights"])+np.asarray(spec["bias"])+TAIL*A
    elif kind=="mlp":
        h=np.tanh(x@np.asarray(spec["w1"])+np.asarray(spec["b1"]))
        y=(h@np.asarray(spec["w2"])+np.asarray(spec["b2"]))*25+TAIL*A
    else:raise ValueError("Unknown model kind")
    y=np.asarray(y,float).reshape(5)
    if not np.isfinite(y).all():raise ValueError("Nonfinite predicted value")
    return y-y[2]


def applied_curve(spec,z,baseline,capacity=E):
    raw=infer(spec,z)
    gain=float(spec["gain"])
    if not 0<=gain<=1 or not np.isclose(capacity,E):raise ValueError("Incompatible model")
    slopes=np.diff(raw)/(np.diff(SOC)*capacity)*1000
    slopes=np.clip(slopes,*spec["slope_limits"])
    parent=spec.get("parent")
    base_slopes=(np.diff(applied_curve(parent,z,baseline,capacity)[1])/(np.diff(SOC)*capacity)*1000
                 if parent else baseline*1000)
    slopes=(1-gain)*base_slopes+gain*slopes
    y=np.r_[0.,np.cumsum(slopes*np.diff(SOC)*capacity/1000)]
    return SOC*capacity,y-y[2]


def fit(path,out):
    from sklearn.linear_model import Ridge
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler
    f,ys,m,digest=clean_data(path)
    tr=f.index.get_level_values("split")=="train";dev=f.index.get_level_values("split")=="development"
    if not tr.any() or not dev.any():raise ValueError("Missing training/development contexts")
    X=f[FEATURES].values;sc=StandardScaler().fit(X[tr]);xx=sc.transform(X)
    times=f["slots_to_midnight"].to_numpy()
    common=dict(features=FEATURES, mean=sc.mean_.tolist(),scale=sc.scale_.tolist(),
        gain=GAIN,slope_limits=SLOPE_LIMITS,parent=m["settings"].get("teacher_model"),terminal_slot_min=int(f.index.get_level_values("terminal_slot").min()),
        terminal_slot_max=int(f.index.get_level_values("terminal_slot").max()))
    specs={}
    for target,tag in (("relative_regularized_value_eur","reg"),("relative_value_eur","cash")):
        y=ys[target];slope=y@A/(A@A)
        residual=y-TAIL*A
        if tag=="reg":
            ts=sorted(set(times[tr]))
            specs["time_reg"]=dict(common,kind="time",target=target,times=[float(t) for t in ts],
                slopes=[float(slope[tr & (times==t)].mean()) for t in ts])
            mdl=Ridge(alpha=20.).fit(xx[tr],(slope[tr]-TAIL)*1000)
            specs["linear_reg"]=dict(common,kind="slope",target=target,weights=mdl.coef_.tolist(),bias=float(mdl.intercept_))
            nn=MLPRegressor(hidden_layer_sizes=(8,),activation="tanh",solver="adam",alpha=5.,random_state=0,max_iter=2000,tol=1e-5,learning_rate_init=.01,n_iter_no_change=50)
            nn.fit(xx[tr],residual[tr]/25)
            specs["mlp_reg"]=dict(common,kind="mlp",target=target,w1=nn.coefs_[0].tolist(),
                b1=nn.intercepts_[0].tolist(),w2=nn.coefs_[1].tolist(),b2=nn.intercepts_[1].tolist())
        mdl=Ridge(alpha=20.).fit(xx[tr],residual[tr])
        specs[f"pwl_{tag}"]=dict(common,kind="pwl",target=target,weights=mdl.coef_.T.tolist(),bias=mdl.intercept_.tolist())
    # The exact teacher's seasonal linear value, not the midnight coefficient.
    baseline=np.array([m["fit"][str(month)]["value_eur_kwh"] for month in f.index.get_level_values("month")])
    metrics=[]
    for name,spec in specs.items():
        y=ys[spec["target"]];raw=np.array([infer(spec,z) for z in f.to_dict("records")])
        blend=np.array([applied_curve(spec,z,b)[1] for z,b in zip(f.to_dict("records"),baseline)])
        for split,mask in (("train",tr),("development",dev)):
            for typ,pred in (("raw",raw),("deployed_blend",blend),("teacher",np.array([applied_curve(spec["parent"],z,b)[1] if spec.get("parent") else b*A
                    for z,b in zip(f.to_dict("records"),baseline)]))):
                err=(pred-y)[mask]
                metrics.append(dict(model=name,target=spec["target"],split=split,prediction=typ,
                    mae_eur=float(np.mean(abs(err))),rmse_eur=float(np.sqrt(np.mean(err**2)))))
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    pack=dict(schema=1,dataset_sha256=digest,teacher=m["settings"]["teacher"],parent_model=m["settings"].get("teacher_model"),soc=SOC.tolist(),
        training_contexts=int(tr.sum()),development_contexts=int(dev.sum()),models=specs)
    (out/"models.json").write_text(json.dumps(pack,indent=2,allow_nan=False),encoding="utf-8")
    pd.DataFrame(metrics).to_csv(out/"prediction_metrics.csv",index=False)
    print(pd.DataFrame(metrics).query("split == 'development'").round(3).to_string(index=False))
    return pack


def learned_class():
    """Lazy native import so model fitting can run without the simulator."""
    from run_exp6_native import PilotAgent
    class ValuePilot(PilotAgent):
        def reset(self):
            super().reset()
            self.value_calls=0;self.value_fallbacks=0;self.value_records=[]
        def _terminal_curve_for_gate(self,obs,end):
            from run_20_continuation import features
            if end>=self.env.episode_len:return None # unchanged midnight value
            spec=self.value_model;t=int(self.env.t)
            if not spec["terminal_slot_min"]<=end<=spec["terminal_slot_max"] or t<=0:
                self.value_fallbacks+=1;return None
            try:
                z=features(self.env,self.fs,self,obs,self.value_day,t,end)
                curve=applied_curve(spec,z,self.value,self.battery_cfg.e_max_kwh)
            except (ValueError,KeyError,FloatingPointError):
                self.value_fallbacks+=1;return None
            self.value_calls+=1
            self.value_records.append(dict(t=t,end=end,knots_kwh=curve[0].tolist(),values_eur=curve[1].tolist()))
            return curve
    return ValuePilot


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();fit(a.data,a.out)
