"""Tests for exact keys, diagnostic isolation, and fail-closed audits."""
import numpy as np
from exact_solve_cache import ExactMemo,CacheParityError

def test_cache():
    calls=[]
    def solver(x,scale=1.,*,diagnostics=None):
        calls.append(1)
        if diagnostics is not None:diagnostics["terminal"]=float(x[-1]*scale)
        return x*scale,0.
    m=ExactMemo(solver,max_entries=3);m.enabled=True
    x=np.array([.5,2.])
    d1={"keep":42};q,_=m(x,diagnostics=d1);q[0]=99.
    d2={};q,_=m(x,diagnostics=d2);q[1]=99.
    d3={};q,_=m(x,diagnostics=d3)
    assert len(calls)==2 and np.array_equal(q,x)
    assert d1=={"keep":42,"terminal":2.} and d2==d3=={"terminal":2.}
    assert m.stats["verified_repeat_calls"]==1 and m.stats["cache_hits"]==1
    # Near-identical inputs are DISTINCT, as are absent diagnostics.
    m(np.nextafter(x,1),diagnostics={});m(x)
    assert len(calls)==4
    m.enabled=False;m(x,diagnostics={});assert len(calls)==5
    print("Exact memo keys, reference-first audit, copied results, diagnostics and bypass passed")

def test_mismatch():
    calls=[]
    def solver(x,*,diagnostics=None):
        calls.append(1)
        return x+len(calls),0.
    m=ExactMemo(solver);m.enabled=True
    m(np.array([1.]))
    try:m(np.array([1.]))
    except CacheParityError:pass
    else:raise AssertionError("Non-deterministic repeated output was accepted")
    assert m.stats["cache_hits"]==0
    print("Nonidentical repeated solver result correctly rejected before cache hit")

if __name__=="__main__":test_cache();test_mismatch()
