"""Audit library for Experiment 5 (reuses the existing harness; no repo source touched).

Provides:
  * setup()            -> env, FeatureSpace, fitted PointForecaster + RegimeModel, per-day cache.
                          The per-day plan (schedule S, cap_up0/down0) is pickled to _cache.pkl
                          so the slow build_scaled_plan loop (~230 s) runs only once.
  * empirical conditional spread/price distributions per regime (TRAIN ONLY).
  * block_lp_cvar_emp  -> enhanced CVaR dispatch over MULTI-ATOM empirical scenario trajectories
                          (regime x quantile), risk measure on the remaining-day profit SUM.
  * dispatch_regime_cvar_emp -> receding-horizon controller using the above, absolute-price OR
                          DAM-anchored-spread scenario family.
  * paired_bootstrap   -> paired bootstrap CI of a daily-profit difference.
  * downside_cvar      -> CVaR of the daily-profit lower tail.

Everything else (physics, deliverability guard, single-price settlement clock, DAM/perfect
baselines, point & regime-EV controllers) is imported unchanged from the Exp-4/Exp-5 code.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import cvxpy as cp

EXP5 = Path(__file__).resolve().parent.parent
PVBESS_ROOT = EXP5.parent
for pth in (str(EXP5), str(PVBESS_ROOT)):
    if pth not in sys.path:
        sys.path.insert(0, pth)

import controller as C          # noqa: E402  (also inserts the Exp-4 harness path)
import harness as H             # noqa: E402
from features import FeatureSpace, GATE_STEPS  # noqa: E402
from point_forecaster import PointForecaster   # noqa: E402
from regime_classifier import RegimeModel, label_from_SI, CLASSES  # noqa: E402
from pv_bess_gym.benchmark.tasks import make_task_env, load_protocol, split_days  # noqa: E402

XLSX = str(EXP5.parent / "System_Imbalance_Forecasting_Sensitivity_Analysis_Data_2025.xlsx")
CACHE_PKL = Path(__file__).resolve().parent / "_plan_cache.pkl"
SEED = 0
COARSE = (0, 32, 64)


# --------------------------------------------------------------------------- #
#  Setup: env + forecasters + per-day cache (plan pickled once)
# --------------------------------------------------------------------------- #
def setup(drop_features=None, verbose=True):
    """Build env, FeatureSpace, fit forecasters, and the per-day dispatch cache.

    drop_features: optional list of FeatureSpace feature names to ZERO OUT of every
    feature matrix (used by the latency re-run). Applied by monkey-patching
    block_features on the FeatureSpace instance so point+regime both see it.
    """
    proto = load_protocol()
    env = make_task_env("T1-Nominal", protocol=proto)
    soc0 = float(proto["episode"]["soc_init"])
    L = env.episode_len
    train = split_days(env, "train", proto)
    test = split_days(env, "test", proto)
    alld = list(range(len(env.day_starts)))

    def mon(d):
        return env._ts[env.day_start_index(d)].month
    valid = [d for d in alld if d not in set(train) and d not in set(test) and mon(d) in (8, 9)]

    fs = FeatureSpace(env, L, XLSX)
    if drop_features:
        _apply_drop(fs, drop_features)

    pf = PointForecaster(fs).fit(train, env.day_start_index)
    rm = RegimeModel(fs).fit(train, valid, env.day_start_index)
    if verbose:
        print(f"train={len(train)} valid={len(valid)} test={len(test)} L={L} "
              f"coverage={fs.coverage:.4f} n_feat={len(fs.feat_names)}", flush=True)

    cache = _build_cache(env, test, L, soc0, verbose=verbose)
    return dict(env=env, proto=proto, soc0=soc0, L=L, train=train, valid=valid,
                test=test, fs=fs, pf=pf, rm=rm, cache=cache)


def _apply_drop(fs: FeatureSpace, drop):
    """Zero out named features in every block_features call (keeps column layout/shape)."""
    drop = set(drop)
    names = fs.feat_names
    idx = [i for i, n in enumerate(names) if n in drop]
    if not idx:
        return
    orig = fs.block_features

    def patched(day_start, g, t_end):
        X, G = orig(day_start, g, t_end)
        X = X.copy()
        X[:, idx] = 0.0
        return X, G
    fs.block_features = patched
    fs._dropped_idx = idx
    fs._dropped_names = [names[i] for i in idx]


def _build_cache(env, test, L, soc0, verbose=True):
    """Per-day dispatch inputs. The expensive plan (S, caps) is pickled once."""
    plans = {}
    if CACHE_PKL.exists():
        try:
            plans = pickle.loads(CACHE_PKL.read_bytes())
        except Exception:
            plans = {}
    need = [d for d in test if int(d) not in plans]
    if need:
        if verbose:
            print(f"building plan cache for {len(need)} days ...", flush=True)
        for d in need:
            obs, _ = env.reset(options={"day": int(d), "soc_init": soc0, "activation_seed": SEED})
            plan = H.build_scaled_plan(env, obs, 1.0)
            plans[int(d)] = {
                "S": np.asarray(plan["schedule"], float)[:L],
                "cap_up0": float(plan["cap_up"]), "cap_down0": float(plan["cap_down"]),
            }
        CACHE_PKL.write_bytes(pickle.dumps(plans))
    cache = {}
    for d in test:
        s = env.day_start_index(d); gi = np.arange(s, s + L)
        pl = plans[int(d)]
        cache[d] = {
            "gi": gi, "S": pl["S"], "cap_up0": pl["cap_up0"], "cap_down0": pl["cap_down0"],
            "imb": np.asarray(env._imb[gi], float), "dam": np.asarray(env._dam[gi], float),
            "cup": np.asarray(env._cup[gi], float), "cdn": np.asarray(env._cdn[gi], float),
        }
    return cache


# --------------------------------------------------------------------------- #
#  Empirical conditional distributions per regime (TRAIN ONLY)
# --------------------------------------------------------------------------- #
def empirical_regime_scenarios(rm: RegimeModel, fs: FeatureSpace, train_days, day_start_fn,
                               n_atoms=9):
    """Equiprobable N-atom quantile approximation of the TRAIN conditional distributions.

    Returns dict with, per regime r in CLASSES:
      spread_atoms[r] : (N,) empirical quantiles of (pi_IMB - DAM) | regime r   (DAM-anchored)
      price_atoms[r]  : (N,) empirical quantiles of  pi_IMB        | regime r   (absolute)
    atom weight = 1/N each (quantiles at (i-0.5)/N, i=1..N). Train samples only.
    """
    Xtr, _, Gtr = fs.build_samples(train_days, day_start_fn, target="price")
    si_tr = fs.SI[Gtr]
    ytr = label_from_SI(si_tr, rm.thr_lo, rm.thr_hi)
    price_tr = fs.imb[Gtr]
    spread_tr = price_tr - fs.dam[Gtr]
    levels = (np.arange(n_atoms) + 0.5) / n_atoms
    spread_atoms, price_atoms = {}, {}
    for r, name in enumerate(CLASSES):
        sel = (ytr == r) & np.isfinite(price_tr) & np.isfinite(spread_tr)
        spread_atoms[name] = np.quantile(spread_tr[sel], levels)
        price_atoms[name] = np.quantile(price_tr[sel], levels)
    return {"spread_atoms": spread_atoms, "price_atoms": price_atoms,
            "levels": levels, "n_atoms": int(n_atoms)}


# --------------------------------------------------------------------------- #
#  Enhanced CVaR dispatch over multi-atom empirical scenario trajectories
# --------------------------------------------------------------------------- #
def block_lp_cvar_emp(p, pv, S, price_paths, probs, e_start, cap_up, cap_down,
                      per_mtu, cup=None, cdn=None, lam=0.5, alpha=0.5):
    """Identical physics/deliverability to harness._block_lp and controller.block_lp_cvar,
    but accepts an ARBITRARY number of scenario price trajectories (not just 3).

    price_paths: list of (H,) arrays. probs: (n_scen,) weights summing to 1.
    Objective: (1-lam)*E[value] + lam*CVaR_alpha[value] (+ deterministic capacity rev),
    where value_s = k * price_paths[s] . (metered - S) summed over the WHOLE block horizon
    (remaining-day trajectory sum -> inter-temporal + SoC coupling retained).
    """
    H_ = len(pv)
    dt, eta, sd, k = p["dt"], p["eta"], p["sd"], p["k"]
    q_dis = cp.Variable(H_, nonneg=True)
    q_ch = cp.Variable(H_, nonneg=True)
    er = cp.Variable(H_ + 1)
    exp = cp.Variable(H_, nonneg=True)
    imp = cp.Variable(H_, nonneg=True)
    curt = cp.Variable(H_, nonneg=True)
    q = q_dis - q_ch
    net = pv + q - curt
    metered = (1.0 - p["loss"]) * exp - (1.0 + p["loss"]) * imp

    if per_mtu:
        cu = cp.Variable(H_, nonneg=True)
        cd = cp.Variable(H_, nonneg=True)
        band_cons = [cu <= p["reserve_cap_kw"], cd <= p["reserve_cap_kw"]]
    else:
        cu = np.full(H_, float(cap_up))
        cd = np.full(H_, float(cap_down))
        band_cons = []

    cons = [
        er[0] == e_start, er >= p["e_min"], er <= p["e_max"],
        er[1:] == sd * (er[:-1] - (dt / eta) * q_dis + (dt * eta) * q_ch),
        exp - imp == net, exp <= p["cap_exp"], imp <= p["cap_imp"], curt <= pv,
        q_dis + cu <= p["P"], q_ch + cd <= p["P"],
        er[:-1] >= p["e_min"] + p["buffer"] + (p["sustain_h"] / eta) * cu,
        er[:-1] <= p["e_max"] - p["buffer"] - (p["sustain_h"] * eta) * cd,
    ] + band_cons

    cap_rev = 0.0
    if per_mtu:
        cap_rev = k * (cup @ cu + cdn @ cd)

    probs = np.asarray(probs, float)
    nS = len(price_paths)
    values = [k * (price_paths[s] @ (metered - S)) for s in range(nS)]
    exp_val = sum(float(probs[s]) * values[s] for s in range(nS))

    # Rockafellar-Uryasev CVaR of the reward (guard the LOW tail)
    eta_var = cp.Variable()
    u = cp.Variable(nS, nonneg=True)
    cvar_cons = [u[s] >= eta_var - values[s] for s in range(nS)]
    cvar = eta_var - (1.0 / alpha) * sum(float(probs[s]) * u[s] for s in range(nS))
    cons += cvar_cons

    obj = cp.Maximize((1.0 - lam) * exp_val + lam * cvar + cap_rev)
    prob = cp.Problem(obj, cons)
    try:
        prob.solve(solver=cp.CLARABEL)
    except Exception:
        pass
    if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        try:
            prob.solve(solver=cp.ECOS)
        except Exception:
            pass
    if exp.value is None:
        m = np.clip(pv, 0.0, p["cap_exp"]) * (1.0 - p["loss"])
        return m, np.zeros(H_), np.full(H_, float(cap_up)), np.full(H_, float(cap_down)), e_start
    metered_v = (1.0 - p["loss"]) * exp.value - (1.0 + p["loss"]) * imp.value
    cu_v = cu.value if per_mtu else cu
    cd_v = cd.value if per_mtu else cd
    return metered_v, (q_dis.value - q_ch.value), np.asarray(cu_v), np.asarray(cd_v), float(er.value[-1])


def dispatch_regime_cvar_emp(env, gi, S, soc0, flex, proba_block_fn, scen, imb, dam,
                             cup, cdn, cap_up0, cap_down0, gates, mode="spread",
                             lam=0.5, alpha=0.5):
    """Receding-horizon regime CVaR over EMPIRICAL multi-atom scenario trajectories.

    mode='spread'   : scenario price[t] = DAM[t] + spread_atom[r,q]  (DAM-anchored, #4)
    mode='absolute' : scenario price[t] = price_atom[r,q]            (unconditional regime price, #3)
    Scenario weight for atom (r,q) = p_r(block) * (1/N). Risk measure on the
    remaining-day profit SUM (daily-trajectory CVaR, per audit #2).
    """
    p = H.phys(env); L = p["L"]
    pv = np.asarray(env._pv_act[gi], float)[:L]; S = np.asarray(S, float)[:L]
    e0 = float(np.clip(soc0 * p["e_max_kwh"], p["e_min"], p["e_max"]))
    per_mtu = (flex == "F2"); track = (flex == "F0"); day_start = int(gi[0])
    atoms = scen["spread_atoms"] if mode == "spread" else scen["price_atoms"]
    N = scen["n_atoms"]
    A = np.stack([atoms[c] for c in CLASSES])   # (3, N)

    if track:
        metered, q, cu, cd, _ = H._block_lp(p, pv, S, S, e0, cap_up0, cap_down0,
                                             per_mtu=False, track=True)
    else:
        metered = np.zeros(L); q = np.zeros(L); cu = np.zeros(L); cd = np.zeros(L)
        gl = [g for g in gates if g < L]; e_start = e0
        for ig, g in enumerate(gl):
            nxt = gl[ig + 1] if ig + 1 < len(gl) else L
            pr = proba_block_fn(day_start, g)          # (L-g, 3)
            Hh = pr.shape[0]
            dblk = dam[g:g + Hh]
            pblk = pr.mean(axis=0)                      # block-mean class prob (3,)
            pblk = pblk / pblk.sum()
            price_paths, probs = [], []
            for r in range(3):
                for qi in range(N):
                    if mode == "spread":
                        price_paths.append(dblk + A[r, qi])
                    else:
                        price_paths.append(np.full(Hh, A[r, qi]))
                    probs.append(pblk[r] / N)
            probs = np.asarray(probs); probs = probs / probs.sum()
            m_blk, q_blk, cu_blk, cd_blk, _ = block_lp_cvar_emp(
                p, pv[g:], S[g:], price_paths, probs, e_start, cap_up0, cap_down0,
                per_mtu=per_mtu, cup=(cup[g:] if cup is not None else None),
                cdn=(cdn[g:] if cdn is not None else None), lam=lam, alpha=alpha)
            napp = nxt - g
            metered[g:nxt] = m_blk[:napp]; q[g:nxt] = q_blk[:napp]
            cu[g:nxt] = cu_blk[:napp]; cd[g:nxt] = cd_blk[:napp]
            e_start = C._advance_soc(p, e_start, q_blk, napp)
    return C._settle(env, gi, metered, q, cu, cd, S, imb, dam, cup, cdn, p)


# --------------------------------------------------------------------------- #
#  Statistics
# --------------------------------------------------------------------------- #
def downside_cvar(daily, alpha):
    """CVaR of the LOWER tail of daily profit: mean of the worst alpha-fraction of days."""
    x = np.sort(np.asarray(daily, float))
    n = len(x)
    k = max(1, int(np.ceil(alpha * n)))
    return float(np.mean(x[:k]))


def paired_bootstrap(a, b, n_boot=10000, ci=0.95, seed=0):
    """Paired bootstrap of mean(a - b) over matched samples (same days).

    Returns (mean_diff, lo, hi, p_excludes_zero_bool, frac_pos).
    """
    a = np.asarray(a, float); b = np.asarray(b, float)
    d = a - b
    n = len(d)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = d[idx].mean(axis=1)
    lo = float(np.quantile(boots, (1 - ci) / 2))
    hi = float(np.quantile(boots, 1 - (1 - ci) / 2))
    md = float(d.mean())
    excludes0 = (lo > 0) or (hi < 0)
    return md, lo, hi, bool(excludes0), float(np.mean(boots > 0))
