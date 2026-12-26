"""Opt-in timing and strictly audited memoization of identical MPC calls.

No change to the original solver, model, physical constraints or settings.
The first repeat of *each* key is solved by the original implementation and
must match exactly before a subsequent identical call can use its result.
"""
from __future__ import annotations
from collections import OrderedDict
import copy
import functools
import inspect
import pickle
import time
import numpy as np


def exact_equal(x,y):
    if isinstance(x,np.ndarray) or isinstance(y,np.ndarray):
        return (isinstance(x,np.ndarray) and isinstance(y,np.ndarray)
                and x.dtype==y.dtype and x.shape==y.shape
                and np.array_equal(x,y,equal_nan=True))
    if isinstance(x,dict):
        return isinstance(y,dict) and x.keys()==y.keys() and all(exact_equal(v,y[k]) for k,v in x.items())
    if isinstance(x,(tuple,list)):
        return type(x) is type(y) and len(x)==len(y) and all(exact_equal(a,b) for a,b in zip(x,y))
    return bool(x==y) or (isinstance(x,(float,np.floating)) and isinstance(y,(float,np.floating))
                         and np.isnan(x) and np.isnan(y))


class ExactMemo:
    def __init__(self,solver,max_entries=4096):
        self.solver=solver
        self.signature=inspect.signature(solver)
        self.max_entries=max_entries
        self.entries=OrderedDict()
        self.enabled=False
        self.reset_stats()

    def reset_stats(self):
        self.stats=dict(mpc_calls=0,original_mpc_calls=0,verified_repeat_calls=0,
                        cache_hits=0,uncacheable_calls=0,mpc_wall_s=0.,
                        cached_mpc_wall_s=0.,key_wall_s=0.)

    def __call__(self,*args,**kwargs):
        now=time.perf_counter();self.stats["mpc_calls"]+=1
        try:
            if not self.enabled:
                self.stats["original_mpc_calls"]+=1
                return self.solver(*args,**kwargs)
            bound=self.signature.bind(*args,**kwargs)
            bound.apply_defaults()
            caller_diag=bound.arguments.get("diagnostics")
            # This specific solve_in_day implementation never reads diagnostic
            # input; it only adds exported values after solving.
            local_diag=None if caller_diag is None else {}
            bound.arguments["diagnostics"]=local_diag
            key_input=dict(bound.arguments,diagnostics=caller_diag is not None)
            start=time.perf_counter()
            try:key=pickle.dumps(key_input,protocol=5)
            except (TypeError,pickle.PickleError,AttributeError):
                self.stats["uncacheable_calls"]+=1
                self.stats["original_mpc_calls"]+=1
                return self.solver(*args,**kwargs)
            finally:self.stats["key_wall_s"]+=time.perf_counter()-start
            saved=self.entries.get(key)
            if saved is not None and saved[0]:
                self.entries.move_to_end(key);self.stats["cache_hits"]+=1
                result,diagnostics=copy.deepcopy(saved[1])
                if caller_diag is not None:caller_diag.update(diagnostics)
                self.stats["cached_mpc_wall_s"]+=time.perf_counter()-now
                return result
            # Miss or first exact repeat: always run the untouched solver.
            self.stats["original_mpc_calls"]+=1
            try:result=self.solver(*bound.args,**bound.kwargs)
            finally:
                if caller_diag is not None:caller_diag.update(local_diag)
            current=(result,local_diag)
            if saved is not None:
                self.stats["verified_repeat_calls"]+=1
                if not exact_equal(current,saved[1]):
                    raise CacheParityError("Identical MPC inputs gave different native solutions. "
                                           "Resume without --cache-identical-solves.")
            self.entries[key]=(saved is not None,copy.deepcopy(current))
            self.entries.move_to_end(key)
            while len(self.entries)>self.max_entries:self.entries.popitem(last=False)
            return result
        finally:self.stats["mpc_wall_s"]+=time.perf_counter()-now


class CacheParityError(Exception):
    """Not a controller solver RuntimeError: abort rather than trade fallback."""


class SolveTiming:
    def __init__(self):
        self.enabled=False
        self.reset()
    def reset(self):
        self.stats=dict(cvxpy_solves=0,cvxpy_wall_s=0.,compilation_s=0.,
                        compilation_measured=0,solver_reported_s=0.,solver_time_measured=0)
    def wrap(self,original):
        @functools.wraps(original)
        def timed(problem,*args,**kwargs):
            if not self.enabled:return original(problem,*args,**kwargs)
            start=time.perf_counter()
            try:return original(problem,*args,**kwargs)
            finally:
                self.stats["cvxpy_solves"]+=1
                self.stats["cvxpy_wall_s"]+=time.perf_counter()-start
                # CVXPY exposes these statistics when supported by the backend.
                try:
                    v=problem.compilation_time
                    if v is not None and np.isfinite(v):
                        self.stats["compilation_s"]+=float(v)
                        self.stats["compilation_measured"]+=1
                    st=problem.solver_stats
                    v=None if st is None else st.solve_time
                    if v is not None and np.isfinite(v):
                        self.stats["solver_reported_s"]+=float(v)
                        self.stats["solver_time_measured"]+=1
                except (AttributeError,TypeError,ValueError):pass
        return timed


_memo=None
_timer=None

def configure(enabled,profile):
    """Called per job, once per process; preserve bounded cache across jobs."""
    global _memo,_timer
    if not enabled and not profile and _memo is None:return
    if _memo is None:
        import run_exp6_native as pilot
        import cvxpy as cp
        _memo=ExactMemo(pilot.solve_in_day)
        pilot.solve_in_day=_memo
        _timer=SolveTiming()
        cp.Problem.solve=_timer.wrap(cp.Problem.solve)
    _memo.enabled=bool(enabled);_memo.reset_stats()
    _timer.enabled=bool(profile);_timer.reset()

def statistics():
    if _memo is None:return {}
    return dict(_memo.stats,**_timer.stats,cache_entries=len(_memo.entries))
