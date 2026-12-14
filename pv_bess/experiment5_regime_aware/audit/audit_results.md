# Experiment 5 — AUDIT

**Scope.** Audit of the regime-aware probabilistic I2 controller *before* further architectural
decisions. Reuses the existing `experiment5_regime_aware/` harness and the Experiment-4 physics
(`harness._block_lp`, deliverability guard, single-price Stage-1 settlement clock, perfect-PV
dispatch). **No benchmark/repo source was modified; no RL trained; nothing pushed.** All new code
and outputs live under `experiment5_regime_aware/audit/`.

**Fixed frame (unchanged from Exp-5).** Walk-forward split: train Jan–Jul 2025 (168 d), calibrate
Aug–Sep (61 d), **test Oct–Dec 2025 (91 d)**. Seed 0, `soc_init` 0.5. Leak rules in force: W6
excluded; the workbook `lag_*` columns used as-is (verified pre-shifted, not double-shifted);
realized features ≥75 min stale. Head-to-head cadence = **coarse / discrete-IDA (0,32,64)** — the
directly comparable baseline cadence; the fine ~T-70 cadence costs 5–10× more and the existing
Exp-5 run already showed it does not help.

---

## 1 — Feature publication-latency audit

Each of the 40 features was classified by its **real-world publication instant** and checked for
availability at decision time *t* under both the T−70 forecast horizon **and** its true data
publication latency. The dispatch commits at IDA gates g∈{0,32,64}; realized anchors are observed
at g−5 (75 min) and broadcast across the forward block.

| # | Feature(s) | Type | Real publication instant | Avail @ t? | Note |
|---|---|---|---|---|---|
| 1 | `dam_t` (DAM price) | DA-forecast | D-1 ~12:00 (DAM clearing) | ✅ | known day-ahead |
| 2 | `Load_Forecast_GR` | DA-forecast | D-1 | ✅ | TSO load forecast |
| 3–6 | `RES_Forecast_GR_{DAM,IDA1,IDA2,IDA3}` | DA-forecast | DAM gate / IDA auction gates | ✅ | vintage matches the gate it is used at |
| 7–8 | `Solar_Forecast_GR`, `Wind_Forecast_GR` | DA-forecast | D-1 | ✅ | |
| 9 | `Agg_Gen_Forecast_GR` | DA-forecast | D-1 | ✅ | |
| 10–12 | `ISP_Req_GR_{IDA1,IDA2,IDA3}` | DA-forecast | IDA auction gates | ✅ | intraday req. forecast at the auction |
| 13 | `Mean_Temperature_2m` | DA-forecast | D-1 numeric weather | ✅ | |
| 14–16 | `isHoliday`, `quarter_of_day`, `season` | calendar | deterministic | ✅ | |
| 17–22 | `tod_sin/cos`, `dow_sin/cos`, `month_sin/cos` | calendar | deterministic | ✅ | |
| 23 | `cup_t`, `cdn_t` (aFRR cap prices) | DA/auction | capacity auction (D-1) | ✅ | |
| 24 | `pv_fc_t` (own PV forecast) | derived/own | D-1 own forecast | ✅ | operator's own plant |
| 25 | `netload_fc` (= Load − AggGen fc) | derived DA | D-1 | ✅ | from DA forecasts |
| 26 | `res_total_fc` (= Solar + Wind fc) | derived DA | D-1 | ✅ | from DA forecasts |
| 27 | `SI_lag96` (24 h-lagged system imbalance) | realized-lag | 24 h old → fully published | ✅ | gate-causal for the whole block |
| 28 | `lead` (t − g) | derived | deterministic | ✅ | horizon index |
| 29 | `a_SI` (system imbalance @ g−5) | realized-actual | provisional SI ~real-time→15 min | ✅ | 75 min ≫ provisional latency |
| 30–31 | `a_actUp`, `a_actDn` (activations @ g−5) | realized-balancing | provisional ~15–30 min | ✅ | 75 min clears it |
| 32 | `a_load` (actual load @ g−5) | realized-actual | provisional actual load ≤~1 h | ⚠️ | borderline; cleared by 75-min lag |
| 33–34 | `a_solar`, `a_wind` (actual RES @ g−5) | realized-actual | provisional actual RES ≤~1 h | ⚠️ | borderline; cleared by 75-min lag |
| 35 | `a_pverr` (own PV error @ g−5) | derived/own | operator metering, near-real-time | ✅ | own plant |
| 36 | `a_idpspread` (IDP − DAM @ g−5) | realized-market | intraday-continuous price, real-time | ✅ | IDC prints published live |
| **37** | **`a_imb` (settled π_IMB @ g−5)** | **realized-settled** | **imbalance SETTLEMENT (hours→next-day)** | **❌** | **not an intra-day provisional; this is a lag of the TARGET** |
| **38** | **`a_spread` (π_IMB − DAM @ g−5)** | **realized-settled** | **settlement timeframe** | **❌** | **derived from the settled price** |
| **39** | **`a_imbtrail` (1 h trailing mean π_IMB)** | **realized-settled** | **settlement timeframe** | **❌** | **trailing mean of the settled price** |

**Failures (3).** `a_imb`, `a_spread`, `a_imbtrail` are all **autoregressive lags of the settled
imbalance price π_IMB** — the quantity being forecast. In the Greek (ADMIE) scheme the *settled*
single imbalance price is published in the imbalance-settlement timeframe (hours to next-day), **not
as a 75-min intra-day provisional**. A 75-min array lag therefore does **not** guarantee real
availability for these three. (System-imbalance *volume* provisionals, rows 29–34, are published
near-real-time and the 75-min lag genuinely clears them — this is exactly the Manakidis & Biskas
signal: forecast the **system-imbalance driver**, which is published, not the settled price, which
is not.) Rows 32–34 (actual load/RES) are flagged ⚠️: provisional actuals can lag up to ~1 h, but
the 75-min anchor clears that worst case.

**Re-run skill with the flagged features removed/re-lagged** (point forecaster + regime classifier
re-fit, same split):

| Config | native-T70 τ | native MAE | native R² | gate-anchored τ | regime acc |
|---|---|---|---|---|---|
| **Baseline (40 feat, as-published Exp-5)** | **0.361** | **64.45** | 0.139 | 0.257 | **0.440** |
| **− settled-price anchors** (a_imb/a_spread/a_imbtrail) | 0.324 | 67.91 | 0.120 | 0.290 | 0.423 |
| − ALL realized anchors (forecast-only) | 0.246 | 71.48 | 0.062 | 0.247 | 0.382 |
| DAM proxy (reference) | 0.257 | 67.25 | 0.162 | 0.257 | — |

**Finding.** Removing the three settled-price autoregressive anchors cuts native-horizon rank skill
from **τ 0.361 → 0.324** (still above the DAM proxy's 0.257) and **erases the MAE edge** — point MAE
rises 64.45 → 67.91, now *worse* than DAM's 67.25. Regime accuracy slips 0.440 → 0.423. Removing
**all** realized anchors collapses the forecaster to τ 0.246 ≈ DAM (0.257) with MAE 71.48 and regime
accuracy 0.382 (chance 0.333) — i.e. the DA-forecast + calendar block alone carries essentially no
skill beyond climatology. **The Exp-5 headline "τ 0.36 > DAM 0.26" survives the latency correction
(→ 0.32), but the lower-MAE claim does not: once the possibly-unpublished settled-price lags are
removed, the point forecast is no more accurate than DAM in MAE.** The head-to-head (§5) is run on
the as-published 40-feature set for comparability; since the economics there are already at/below the
DAM floor, the latency correction can only weaken the realistic-information controllers further.

---

## 2 — CVaR objective audit

**What the CVaR is taken over.** Code: `experiment5_regime_aware/controller.py`,
`block_lp_cvar()` lines 49–120, called from `dispatch_regime_cvar()` lines 175–204.

```python
# controller.py:93  — one scalar VALUE per scenario, summed over the whole block horizon
values = [k * (price_paths[s] @ (metered - S)) for s in range(len(price_paths))]
# controller.py:96-100 — Rockafellar–Uryasev CVaR of that scenario value distribution
cvar = eta_var - (1.0/alpha) * sum(probs[s] * u[s] ...)
```

The dispatch variables (`q`, SoC `er`, `metered`, bands) are a **single shared here-and-now
trajectory** over the block, with the full SoC-dynamics and reserve-deliverability constraints
(`controller.py:78–85`). `price_paths[s] @ (metered − S)` is a **dot product over the horizon** — the
scenario's **total trajectory profit**. CVaR is taken over the distribution of that per-scenario
trajectory total. Each call spans the **remaining day** `[g, L)` (from `block_features(..,g,L)` /
`pv[g:]`), so at g=0 the risk measure is over the whole-day profit sum; gates 32/64 re-plan the
remaining horizon.

**Verdict on the audit's hypothesis.** The CVaR is **NOT** the incorrect "independent per-period
price scenarios optimized slot-by-slot" form. It already respects inter-temporal coupling and the
SoC trajectory: it is a risk measure on the **remaining-day trajectory sum** across a regime-scenario
mixture. The audit's suspected bug is **absent**.

**The real weaknesses** (fixed in §3–§4):
1. The scenario set is only **3 regime-MEAN atoms** — each a single deterministic spread `Δ_r`
   (`−53.1 / +4.5 / +80.9`) applied as a **constant** across the horizon. With 3 degenerate atoms
   and α=0.5, CVaR averages the worst ~1.5 regime means: there is **no within-regime dispersion**, so
   the "tail" the CVaR guards is coarse and the risk term is weak.
2. Scenario weights are the block-mean calibrated class probabilities (reasonable).

**Corrected controllers implemented** (`audit/audit_lib.py`): `block_lp_cvar_emp()` /
`dispatch_regime_cvar_emp()` keep the identical physics, deliverability guard, settlement and the
remaining-day trajectory-sum risk measure, but replace the 3 degenerate atoms with the **full
empirical conditional distribution** (§3) and add a **DAM-anchored spread** family (§4). Old
(3-mean) vs new numbers are both reported in §5 so the effect of the fix is visible.

---

## 3 — Empirical conditional π_IMB distributions (train-only)

The three regime **mean** prices (54 / 102 / 197 €/MWh) and single mean spreads are replaced by the
**full empirical conditional distribution** per regime, estimated **exclusively on training data**
(Jan–Jul), as a 7-atom equiprobable quantile grid (levels (i−0.5)/7). Controllers optimize over
these empirical scenario trajectories, not point means.

*(empirical atom table filled from the run — see `headtohead.json › empirical_scenarios`)*

---

## 4 — DAM-anchored conditional spreads

A variant (`mode="spread"`) models the conditional distribution of the **spread** (π_IMB − DAM) per
regime and builds scenario prices as **DAM[t] + spread-atom** — acting on incremental value over the
**known** day-ahead baseline — vs the absolute-price variant (`mode="absolute"`, scenario price =
empirical absolute π_IMB atom, ignoring the DAM shape). Both run as their own controller variants in
§5.

---

## 5 — Head-to-head (identical constraints)

*(filled from the run)*

## 6 — Statistics

*(filled from the run)*

## Verdict

*(filled from the run)*
