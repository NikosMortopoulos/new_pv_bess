"""Calendar-only tests; no native simulator invocation."""
import ast
import datetime as dt
from pathlib import Path
import numpy as np


def test_windows():
    # Extract the pure calendar helper so no simulator/workbook is required.
    tree=ast.parse(Path(__file__).with_name("run_seasonal_values.py").read_text())
    keep=[n for n in tree.body if (isinstance(n,ast.FunctionDef) and n.name=="windows") or
          (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ("TRAIN_MONTHS","HOLDOUT_MONTHS") for t in n.targets))]
    ns={"dt":dt,"np":np}
    exec(compile(ast.Module(body=keep,type_ignores=[]),"<calendar>","exec"),ns)
    class Env:
        num_days=365
        episode_len=96
        def day_date(self,d):return dt.date(2025,1,1)+dt.timedelta(days=d)
        def day_start_index(self,d):return d*96
    class FS:
        L=96
        feat_names=["dam_t"]
        def block_features(self,*args):return np.ones((96,1)),None
    rows,_=ns["windows"](Env(),FS())
    days=[d for r in rows for d in r["days"]]
    assert len(days)==len(set(days))
    assert {r["month"] for r in rows if r["split"]=="train"}==set(ns["TRAIN_MONTHS"])
    assert {r["month"] for r in rows if r["split"]=="validation"}==set(ns["HOLDOUT_MONTHS"])
    assert sum(r["split"]=="development" for r in rows)==8
    for r in rows:
        a,b=r["days"]
        assert b==a+1 and Env().day_date(a).month==Env().day_date(b).month==r["month"]
    smoke,_=ns["windows"](Env(),FS(),smoke=True)
    assert len(smoke)==4
    print("Calendar split passed:",{k:sum(r["split"]==k for r in rows) for k in ("train","development","validation")})

if __name__=="__main__":test_windows()
