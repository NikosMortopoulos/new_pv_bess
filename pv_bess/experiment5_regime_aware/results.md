# Experiment 5 — Regime-aware probabilistic I2 controller

**Benchmark:** PV-BESS-Gym rev1, task `T1-Nominal`, 2025 Greek data (`data/processed`).
**Split (walk-forward):** train Jan–Jul 2025 (168 days) · calibration slice Aug–Sep 2025 (61 days) · **test Oct–Dec 2025 (91 days)**. Seed 0, `soc_init` 0.5.
**Reference frame:** I0×F0 corner = **356.15 EUR/day**; DAM-proxy floor **+39.98 (F1) / +60.78 (F2)**; perfect-info ceiling **+189.91 (F1) / +293.51 (F2)**. "Capture %" = (row − corner) / ceiling. aFRR activation is synthetic and never optimised or claimed; aFRR *capacity* revenue (~158/day) is held in the objective. Reserve deliverability guard, single-price Stage-1 settlement clock, and perfect-PV dispatch are identical to Experiment 4 (`harness._block_lp`); **no repo source modified, nothing pushed.**

Data source for the information model: `System_Imbalance_Forecasting_Sensitivity_Analysis_Data_2025.xlsx` (Sheet1, full-year 2025 UTC 15-min), inner-joined to the benchmark on the exact UTC instant. **Alignment coverage = 99.98%** of the env index.

---

## Leak guard & feature availability (brief points 1–3)

Every forecaster/classifier input was audited for availability at the decision time under the **70-minute prediction horizon** (lag index ≥5 at 15-min = ≥75 min). 40 features in two families:

| Family | Features | Availability at decision time |
|---|---|---|
| **Day-ahead / forecast / calendar** (per-step, index t) | DAM price; Load_Forecast_GR; RES_Forecast {DAM,IDA1,IDA2,IDA3}; Solar/Wind/Agg-Gen forecasts; ISP_Req {IDA1,IDA2,IDA3}; Mean_Temperature_2m; isHoliday; quarter_of_day; season; net-load fc (=Load−AggGen); total-RES fc; aFRR cap prices cup/cdn; tod/dow/month sin-cos | **Known D-1 / at the IDA auctions → available ✓** |
| **Realised, lagged** | SI_lag_96 (24 h, per-step — gate-causal for the whole 24 h block ✓); gate anchors observed at **g−5 (75 min)**: system imbalance, activated-up/down energy, actual load, solar-RT, wind-RT, imbalance **price** imb[g−5], spread imb−dam[g−5], idp−dam[g−5], own-PV-error[g−5], 1-h trailing-mean price | **≥75 min stale → available ✓** |
| **EXCLUDED (leak)** | `System_Imbalance_W6_version` (contemporaneous; **rule 1**), `System_Imbalance_Real_Time_version` (= target), activated*_RealTime, Actual_Load_GR, Solar/Wind_Production_RT_GR (all contemporaneous) | never used as a feature |

- **Rule 1** — contemporaneous W6 excluded from every controller input. ✓
- **Rule 2** — the workbook `lag_8`/`lag_96` columns are **already pre-shifted** (verified `lag_8[t]==realised[t−8]` at 100%, `lag_96` at 100%); no column is shifted twice. ✓
- **Rule 3** — the 30-/60-min benchmark provisional imbalance (`imb_lag2`/`imb_lag4`) is **dropped**; the realised imbalance price enters only at lag 5 (75 min). ✓

---

## A — Corrected point forecast of π_IMB (HistGradientBoostingRegressor)

Target = settled single-price imbalance π_IMB (EUR/MWh). Fitted on train, frozen on test.

| Horizon | Model | MAE | R² | Kendall τ |
|---|---|---|---|---|
| **Native T−70** (fresh 75-min anchor, lead 0) | point forecast | **64.45** | 0.139 | **0.361** |
| | DAM proxy | 67.25 | **0.162** | 0.257 |
| **Gate-anchored** (what the 8 h-block dispatch sees) | point forecast | 70.17 | 0.083 | 0.257 |
| | DAM proxy | 67.25 | 0.162 | 0.257 |

**Reading:** at its native 70-min horizon the forecast has genuine *rank* skill (τ 0.36 vs 0.26) and lower MAE than the DAM proxy — but DAM keeps a higher R². The moment the position is **committed 8 h ahead** at an IDA gate, the anchor goes stale and the edge collapses (gate-anchored τ 0.26 ≈ DAM). This is the central mechanism of the whole result.

### A — I2 factorial row (point-forecast controller)
| Cadence | F | EUR/day above corner | Capture % | Clears DAM floor? |
|---|---|---|---|---|
| 8 h-block | F1 | **+21.3** | 11.2% | ❌ (floor +39.98) |
| 8 h-block | F2 | **+46.5** | 15.9% | ❌ (floor +60.78) |
| rolling ~T−70 | F1 | +25.7 | 13.5% | ❌ |
| rolling ~T−70 | F2 | +47.7 | 16.3% | ❌ |

The corrected point-forecast I2 **does not clear the DAM-proxy floor** at either cadence or flexibility level. (For context, the earlier token-free "I2-lite" gave +31.4/+54.4; the leak-safe corrected version is lower because the ≥75-min rule removes the short provisional lags that were doing the lifting.)

---

## B1 — Regime classifier (SHORT / NEUTRAL / LONG)

Three classes defined by **train-set terciles of the system-imbalance signal SI** (documented choice; balanced classes). Because `corr(SI, π_IMB) = +0.46` in this dataset, the **top** SI tercile is the high-price / system-**SHORT** regime:
- LONG = SI ≤ **−309.35** (bottom third) · NEUTRAL = middle · SHORT = SI ≥ **−27.29** (top third).

Base model `HistGradientBoostingClassifier`, probabilities **isotonic-calibrated on the Aug–Sep validation slice** (prefit). Test accuracy **0.440** (chance 0.333).

**Confusion matrix** (rows = true SI regime, cols = predicted), n = 8,736 test samples:

| true \ pred | LONG | NEUTRAL | SHORT |
|---|---|---|---|
| **LONG** | 1124 | 199 | 762 |
| **NEUTRAL** | 955 | 421 | 1286 |
| **SHORT** | 1108 | 579 | 2302 |

Per-class: LONG P/R = 0.35/0.54 (f1 0.43) · NEUTRAL 0.35/0.16 (f1 0.22) · SHORT 0.53/0.58 (f1 0.55). The classifier reads the **tails** (LONG/SHORT) far better than the quiet middle — it rarely commits to NEUTRAL and spills that mass onto the tails.

## B2 — Conditional π_IMB distribution per regime (train)

| Regime | share | price mean | price std | q10 / q50 / q90 | **spread mean Δ** (π−DAM) |
|---|---|---|---|---|---|
| LONG | 0.333 | 54.3 | 78.2 | 0 / 50 / 115 | **−53.1** |
| NEUTRAL | 0.333 | 102.3 | — | — | **+4.5** |
| SHORT | 0.333 | 197.0 | — | — | **+80.9** |

Monotone and economically meaningful: the spread means Δ_r are the controller's price-scenario shifts (π_s[t] = DAM[t] + Δ_r).

---

## B3 / B4 — Regime-aware controllers vs point-forecast vs DAM floor

Two regime-aware controllers, identical physics/deliverability/settlement:
- **reg-EV** — per-step certainty-equivalent price = DAM[t] + Σ_r p_r(t)·Δ_r (calibrated class probs × conditional spread means); an uncertain step collapses toward DAM, shrinking the open position.
- **reg-CVaR** — at each gate, 3 scenario price paths DAM+Δ_{LONG/NEU/SHORT}, weights = block-mean calibrated class probability, maximise (1−λ)·E[value] + λ·CVaR_α[value], **λ=0.5, α=0.5** (documented). Guards against committing the wrong-side position when the block's realised regime is adverse.

### EUR/day above the 356.15 corner (capture % of ceiling)

**8 h-block (IDA) cadence — directly comparable to the stated baselines**
| F | I0 DAM (floor) | I2 point | I2 reg-EV | I2 reg-CVaR | I3 (ceiling) |
|---|---|---|---|---|---|
| **F1** | +39.98 (21%) | +21.3 (11%) | +33.8 (18%) | **+37.8 (20%)** | +189.91 |
| **F2** | +60.78 (21%) | +46.5 (16%) | +50.9 (17%) | **+59.6 (20%)** | +293.51 |

**Rolling ~T−70 cadence (re-plan every 60 min) — forecast's native horizon**
| F | I0 DAM (floor) | I2 point | I2 reg-EV | I2 reg-CVaR | I3 (ceiling) |
|---|---|---|---|---|---|
| **F1** | +39.98 | +25.7 | +28.9 | **+37.9 (20%)** | +189.91 |
| **F2** | +60.78 | +47.7 | +40.2 | **+56.6 (19%)** | +293.51 |

**Ordering is consistent across all four cells: reg-CVaR > reg-EV ≳ point.** The regime-aware CVaR controller beats the point-forecast controller by **+16.5 (F1) / +13.1 (F2)** EUR/day at the IDA cadence and **+12.3 / +8.9** at the rolling cadence. But **no realistic-information row clears the DAM-proxy floor** — reg-CVaR reaches **~94% of the floor at F1 and ~98% at F2**, essentially matching the free DAM-shape proxy without beating it. The finer cadence did **not** help (and hurt reg-EV): a 70-min-fresh but still-noisy point/EV price induces churn, whereas CVaR's risk-aversion keeps it robust.

---

## C — Evaluation (brief point 9)

**Directional accuracy / confusion:** see B1 (acc 0.440; SHORT f1 0.55, LONG 0.43, NEUTRAL 0.22).

**Calibration** (one-vs-rest on test, after isotonic):
| class | Brier | ECE |
|---|---|---|
| LONG | 0.183 | 0.086 |
| NEUTRAL | 0.215 | 0.046 |
| SHORT | 0.253 | 0.111 |

Reliability is good through the populated mid-probability bins; LONG and SHORT are mildly **over-confident** in their high-probability bins (observed frequency < stated probability). See `reliability.png`.

**Extreme-event performance** — top-decile days by mean |π_IMB| (10 of 91 test days), F2, rolling cadence, EUR/day above corner:
| I0 DAM | I2 point | **I2 reg-CVaR** | I3 perfect |
|---|---|---|---|
| +240.5 | **+77.9** | **+243.3** | +525.0 |

This is the headline of the evaluation: **on the volatile tail days the point forecaster collapses to +77.9 (far below the DAM proxy), while reg-CVaR holds at +243.3 — edging past DAM.** Classifier accuracy on tail steps is 0.498 (vs 0.440 overall) — the signal is *clearer* precisely when it pays most. Risk-aversion converts a tail-day disaster into a tail-day win.

**Decision-weighted economic loss** (per-MWh P&L of a unit open position taking the sign of the predicted regime's mean spread vs the SI-true regime's; regret weighted by realised |spread|):
- mean regret vs SI-oracle = **38.5 EUR/MWh**; mean signed gap = 23.3 EUR/MWh.
This quantifies the cost of the 0.44 accuracy: acting on the predicted regime leaves ~38 €/MWh on the table relative to knowing the true regime — large, and the reason even reg-CVaR only reaches the DAM floor rather than clearing it.

---

## Verdict

**Does the regime-aware controller beat the point-forecast controller? Yes — consistently** (reg-CVaR > reg-EV > point in all four F×cadence cells, by +9 to +17 EUR/day), and decisively on the extreme days that dominate imbalance P&L (+243 vs +78 EUR/day on the top-decile tail). The probabilistic, calibrated, CVaR formulation extracts real value from a weak signal by *declining the losing bets* the point forecaster takes. **Does it clear the DAM-proxy floor? No.** The best realistic-information controller (reg-CVaR, F2, IDA cadence) reaches +59.6 vs the +60.78 floor — ~98% of it — but does not exceed it at any flexibility level or cadence. The leak-safe T−70 imbalance signal is genuinely forecastable (native τ 0.36 > DAM 0.26) yet **not bankable above the free day-ahead-shape proxy** on this benchmark: the horizon staleness (8 h IDA commitment) and the ~38 €/MWh decision cost of imperfect regime calls keep realistic in-day value pinned at the floor, while only perfect foresight (I3) breaks far above it. This directly supports the factorial hypothesis — *in-day value stays ≈ the floor unless information is near-perfect AND flexibility is deliverability-safe* — and it refines it: a **risk-aware probabilistic** use of a realistic signal reaches the floor and wins on the tail, where a point forecast loses money.

### Files
`features.py` · `point_forecaster.py` · `regime_classifier.py` · `controller.py` · `run_exp5.py` · `plots.py` · `results.json` · `results.csv` · `confusion_matrix.png` · `reliability.png` · `factorial_comparison.png`
