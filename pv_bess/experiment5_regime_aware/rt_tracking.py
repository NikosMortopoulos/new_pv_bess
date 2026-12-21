"""Instantaneous lexicographic delivery guard for T1 v2.

All powers are AC kW.  The settlement target includes requested activation,
as in native v2; the battery base setpoint excludes it.  No price is used.
"""
from math import isfinite


def clip(x, lo, hi):
    return min(max(float(x), float(lo)), float(hi))


def meter_kw(pv, base, activation, grid):
    export = grid.export_cap_kw if grid.allow_export else 0.
    imp = grid.import_cap_kw if grid.allow_import else 0.
    net = clip(pv + base + activation, -imp, export)
    return net * (1.-grid.loss_frac if net >= 0. else 1.+grid.loss_frac)


def reserve_feasible_interval(dis, ch, activation, rating, cu, cd, action_lo, action_hi):
    """Physical interval first, then committed reserve headroom.

    If headroom and physical restrictions conflict, choose the physical
    endpoint with minimum headroom violation and explicitly flag the conflict.
    This does not claim that both obligations can be satisfied.
    """
    physical_lo = max(-ch-activation, -rating, action_lo)
    physical_hi = min(dis-activation, rating, action_hi)
    if physical_lo > physical_hi:
        raise RuntimeError("No physically feasible real-time action")
    reserve_lo, reserve_hi = -rating+cd, rating-cu
    lo, hi = max(physical_lo,reserve_lo), min(physical_hi,reserve_hi)
    if lo <= hi:
        return lo, hi, False
    q = physical_hi if physical_hi < reserve_lo else physical_lo
    return q, q, True


def minimum_imbalance_interval(pv, activation, scheduled, safe_lo, safe_hi, grid):
    """All base powers minimizing absolute current-slot imbalance.

    The native meter is monotone, piecewise linear and clipped at the PCC.
    Its reachable interval is therefore exactly the meter at both endpoints.
    Clip the settlement target to that interval and invert the meter. At a
    saturated endpoint there can be multiple optimal actions; retain that
    interval rather than overriding the economic tie-break unnecessarily.
    """
    if not all(isfinite(x) for x in (pv,activation,scheduled,safe_lo,safe_hi,grid.loss_frac)):
        raise ValueError("Nonfinite tracking inputs")
    if safe_lo > safe_hi or not 0 <= grid.loss_frac < 1:
        raise ValueError("Invalid tracking interval or loss")
    target=scheduled+activation
    mlo=meter_kw(pv,safe_lo,activation,grid)
    mhi=meter_kw(pv,safe_hi,activation,grid)
    closest=clip(target,mlo,mhi)
    # A fully saturated interval has constant settled power.
    if abs(mhi-mlo)<1e-10:
        return safe_lo,safe_hi,abs(closest-target)
    export=grid.export_cap_kw if grid.allow_export else 0.
    imp=grid.import_cap_kw if grid.allow_import else 0.
    inverse=closest/(1.-grid.loss_frac if closest>=0 else 1.+grid.loss_frac)-pv-activation
    q=clip(inverse,safe_lo,safe_hi)
    export_meter=export*(1.-grid.loss_frac)
    import_meter=-imp*(1.+grid.loss_frac)
    if abs(closest-export_meter)<1e-8:
        lo,hi=q,safe_hi
    elif abs(closest-import_meter)<1e-8:
        lo,hi=safe_lo,q
    else:
        lo=hi=q
    return lo,hi,abs(closest-target)
