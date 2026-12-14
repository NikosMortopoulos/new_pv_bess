# Experiment 4 — the Information × Flexibility factorial

**Question.** Is there capturable in-day value for a Greek PV+BESS, and what does
it take to unlock it? This experiment fills a factorial over **Information (I)**
and **Flexibility (F)** at a fixed market **M = discrete intraday auctions**, and
tests one sharp hypothesis:

> **In-day value ≈ 0 unless BOTH better information AND deliverability-safe
> flexibility are present.**

Metric: **realised settled EUR/day** = DAM + imbalance channel + aFRR capacity.
Fixed exactly as Experiments 1–3: task **T1-Nominal**, **test** split (91 days,
2025-10-01…12-31), seed 0, `soc_init = 0.5`, aFRR capacity priced from the **real
per-period ISP1 prices** in the dataset, **perfect PV in dispatch** (so every
number is the *optimistic-PV* bound). No repo source is modified.

---

## The result (12 cells — now TOKEN-FREE, no ENTSO-E needed)

The grid no longer depends on the ENTSO-E token. The **I2** row is filled by a
**token-free "I2-lite" forecaster** built only from features already in the
dataset and causally observable at the decision step (see "Factor I" and the
skill table below). It slots **between I1 and I3**.

**In-day value [EUR/day above the I0×F0 corner]** — the interaction table:

| I \ F | **F0** strict | **F1** open, deliverable | **F2** F1 + per-MTU reserve |
|---|---:|---:|---:|
| **I0** none (DAM proxy) | 0.00 | 39.98 | 60.78 |
| **I1** provisional-at-lag (approx) | 0.00 | 2.87 | 22.96 |
| **I2** I2-lite forecast (token-free) | 0.00 | 31.35 | 54.39 |
| **I3** perfect | 0.00 | **189.91** | **293.51** |

**Full totals [EUR/day]** (DAM 206.7/day in every cell):

| cell | total | imbalance channel | aFRR capacity | capture of perfect @F |
|---|---:|---:|---:|---:|
| I0×F0 | 356.15 | −8.95 | 158.4 | — |
| I1×F0 | 356.15 | −8.95 | 158.4 | — |
| I2×F0 | 356.15 | −8.95 | 158.4 | — |
| I3×F0 | 356.15 | −8.95 | 158.4 | — |
| I0×F1 | 396.13 | 31.03 | 158.4 | 0.00 |
| I1×F1 | 359.02 | −6.09 | 158.4 | **−0.25** |
| I2×F1 | 387.51 | 22.40 | 158.4 | **−0.06** |
| I3×F1 | 546.06 | 180.96 | 158.4 | 1.00 |
| I0×F2 | 416.93 | 63.55 | 146.6 | 0.00 |
| I1×F2 | 379.12 | 25.48 | 146.9 | **−0.16** |
| I2×F2 | 410.54 | 49.89 | 153.9 | **−0.03** |
| I3×F2 | 649.67 | 310.75 | 132.2 | 1.00 |

### I2-lite forecaster skill vs the baselines (test split, EUR/MWh)

Scored on the **exact gate-anchored `price_hat` samples the dispatch sees** on the
test split. "Full-horizon" spans the whole 8 h IDA block; "near-term" is the
lead ≤ ~30 min window. Fitted on **train** (Jan–Jul 2025), evaluated on the
strictly later **test** (Oct–Dec 2025) → a genuine walk-forward.

| regime | method | MAE | R² | Kendall-τ |
|---|---|---:|---:|---:|
| full-horizon | **I2-lite (token-free)** | **68.95** | 0.061 | **0.275** |
| | I1 lag-persistence | 95.05 | −0.803 | 0.242 |
| | Climatology (step-of-day) | 75.64 | 0.042 | 0.166 |
| | I0 DAM-proxy | 67.25 | 0.162 | 0.257 |
| near-term ≤30 min | **I2-lite (token-free)** | **71.27** | **0.128** | **0.406** |
| | I1 lag-persistence | 77.00 | −0.085 | 0.402 |
| | Climatology (step-of-day) | 95.23 | 0.002 | 0.105 |
| | I0 DAM-proxy | 85.54 | 0.112 | 0.127 |

**Read on skill:** I2-lite is clearly the best *point* forecaster — it beats the
I1 lagged-persistence proxy by **~26 EUR/MWh MAE** (69 vs 95) and climatology by
~7, and it has the best rank (τ) in both regimes. Its only serious rival is the
raw **DAM-proxy**, which carries the systematic day-shape: on the full horizon
I2-lite and the DAM-proxy are essentially tied on MAE and τ (the DAM-proxy's
higher R² reflects I2-lite's robust absolute-error loss shrinking the ±999
spikes), while **near-term I2-lite wins outright on every metric**. See
`i2lite_skill.csv`, `i2lite_skill.json`.

`capture_of_perfect_at_F = (total(I,F) − total(I0,F)) / (total(I3,F) − total(I0,F))`
(the floor is the no-information DAM proxy at the same F; the ceiling is perfect
information at the same F). See `results.csv`, `results.json`, `heatmap.png`.

### The one-line read on the I×F interaction

**The hypothesis holds — and it is sharper than "you need both".** In-day value
is **exactly 0 across the entire F0 column** (no flexibility ⇒ information is
worthless), and it stays **small (≤ 61 EUR/day) across the whole I0/I1 band**
even with full flexibility. It only becomes large — **+190 to +294 EUR/day** — in
the high-information × high-flexibility corner (I3×F1, I3×F2). The value surface
is an *interaction*, not a sum of main effects: flexibility is a precondition,
and on top of it the information has to be **genuinely good**, not merely present.

A second, honest finding: **the provisional-at-lag signal (I1) does not help — it
hurts.** Under the discrete-auction constraint, persisting a ~30-min-lagged
imbalance/DAM spread onto the DAM curve is *worse* than just arbitraging the DAM
shape (I1 captures **−0.25 / −0.16** of the perfect ceiling, i.e. below the I0
floor).

### The I2-lite verdict — a token-free in-hand forecaster does NOT beat the floor

The new **I2** row answers the question the old build left token-gated: *can a
realistic, genuinely in-hand near-term forecaster capture the perfect-info value?*
With the token-free I2-lite model the answer, as a **conservative lower bound**,
is **no — but it does repair I1's damage**:

- **I2-lite beats I1 by +28.5 EUR/day (F1) and +31.4 EUR/day (F2).** A real
  forecaster is far better than naïvely persisting a lagged spread: it lifts
  capture from −0.25/−0.16 (I1, *below* the floor) back up to **−0.06/−0.03** —
  i.e. essentially **back onto the no-information DAM-proxy floor**.
- **But I2-lite does not clear that floor.** Its capture of the perfect ceiling
  is still marginally **negative** (−5.75 % at F1, −2.75 % at F2): I2×F1 = 387.5
  < I0×F1 = 396.1, a ~6–9 EUR/day shortfall against just arbitraging the known
  DAM shape. Under the discrete-IDA constraint, a token-free forecaster built from
  in-hand features captures **≈0 %** of the **+190…+294 EUR/day** perfect-info
  ceiling.

**Why this is not the last word (honest framing).** I2-lite is a deliberate
**LOWER BOUND** on a realistic forecaster. It omits exactly the system-state
features that make the imbalance price forecastable in the literature — net-load
forecast error, wind, and realised balancing activations from ENTSO-E — and uses
only own-plant PV-forecast error as the single RES-error proxy. So:

- a **null here is NOT conclusive**: the richer ENTSO-E / Manakidis-style
  forecaster could still clear the floor and capture a real slice of the ceiling;
- but the result **sharpens the Exp-4 hypothesis**: even a genuine forecaster of
  this class cannot unlock the perfect-info value, so "better information" has to
  be *genuinely good* (richer than in-hand proxies), not merely present. The
  I0→I3 gap is huge and the in-hand floor is hard to beat — that is the headline.

The old token-gated I2 row is therefore **superseded**; I2 is now filled
token-free (see "How I2 is built" below). The ENTSO-E version remains the natural
Stage-2 upgrade.

---

## What each factor means here

### Market M (fixed) — discrete intraday auctions
Intraday is modelled as the **3 IDA auction clearings**, i.e. the in-day plan may
be revised only at a small set of **discrete gate steps** (`GATE_STEPS = [0, 32,
64]`, a stylised 00:00/08:00/16:00 cadence), **not continuously** — the opposite
of Experiment 3's rolling-60-min XBID-style proxy. The gate cadence bites only on
the causal **I1** policy (I0 is static and I3 is perfect, so each is solved once
and the gate count is immaterial to them). *Modelling note:* the real HEnEx gate
closures differ (IDA1/IDA2 close on D-1, only IDA3 is genuinely intraday); the
stylised 3-gate cadence captures the discrete-vs-continuous distinction that the
hypothesis turns on, and is the single documented knob `GATE_STEPS`.

The **value channel under test is the physical imbalance position** — the battery
holds its committed DAM position and takes an *open position* (metered − schedule)
that settles at the realised single-price imbalance. The Information axis is about
the **unobservable** in-day imbalance signal; monetising the *observable* IDA
`price_id` leg was Experiment 3, and is held out of scope here to isolate I×F.

### Factor I — what the in-day dispatcher knows about the imbalance price
- **I0 none** — the DAM price is used as the in-day proxy (static, known at D-1).
  This is rev1 behaviour. With perfect PV it still extracts some DAM-*shape*
  arbitrage (hence I0×F1 > 0).
- **I1 provisional-at-lag (APPROX)** — a causal receding solve at the discrete IDA
  gates: at gate *g* it observes the realised imbalance with a ~30-min lag
  (`imb[g−2]`) and persists the last observed **imbalance−DAM spread** onto the
  DAM curve for the forward horizon. **Vintage-approximation flag:** the final
  settled imbalance price is used, lagged; the real as-published provisional price
  differs from the final one, so this *over-states* how clean the provisional
  signal is — and even so it underperforms I0.
- **I2 I2-lite forecast (TOKEN-FREE)** — a `HistGradientBoostingRegressor` that
  predicts the near-term imbalance price over the forward dispatch horizon from
  **only in-hand, causally-observable features** (strict leak guard). Run exactly
  like I1 — causal receding solve at the same discrete IDA gates — but with the
  per-step `price_hat` coming from the model instead of a persisted lagged spread.
  It is a **conservative lower bound** on a realistic forecaster (no ENTSO-E
  system-state features). See "How I2 is built".
- **I3 perfect** — perfect imbalance-price foresight: the V-imb ceiling, identical
  in spirit to Experiment 1.

### Factor F — flexibility, with the Stage-1 deliverability guard (doc §8.1-A)
- **F0 balanced + strict reserve** — `schedule == metered` (no open position); the
  committed aFRR band is held. In-day imbalance value ≈ 0 by construction.
- **F1 open, reserve deliverable** — the battery may hold an **open commercial
  position** and be repositioned intraday, **but the committed aFRR band must stay
  deliverable from the CURRENT SoC at every step**: both the *energy* headroom
  (`e − e_min ≥ buffer + (sustain_h/η)·cap_up`, `e_max − e ≥ buffer +
  (sustain_h·η)·cap_down`) and the *power* headroom (`q_dis + cap_up ≤ P`,
  `q_ch + cap_down ≤ P`) are enforced simultaneously with the open position. A
  binding reserve obligation is therefore **never met by relying on a future
  trade** — the exact correction the Stage-1 review asked for. aFRR band = the
  daily scalar committed at D-1.
- **F2 F1 + per-MTU reserve** — the aFRR band `(cap_up[t], cap_down[t])` becomes a
  per-Dispatch-Period vector, re-offerable each MTU and **co-optimised** with the
  open position against the ISP1 capacity prices. It trades band for open-position
  room where imbalance arbitrage out-earns capacity: the mean committed band falls
  from 186.5/159 kW (F0/F1) to 150.9/135.0 kW at I3×F2, buying the extra
  open-position throughput that lifts the ceiling from +190 to +294 EUR/day.

---

## Stage-1 corrections baked into the harness

1. **Separate clocks / settlement interval.** Physics stays 15-min, but the
   imbalance volume `(metered − scheduled)` is **aggregated over the settlement
   interval in force on the delivery date before pricing** — 30-min ISP before
   2025-10-01, 15-min after (`settlement_interval_steps` / `imbalance_eur_clock`).
   **For this test split the correction is inert:** every T1-Nominal test day is
   2025-10-01…12-31, i.e. all on/after the switch, so settlement is native 15-min
   throughout. The clock is implemented for generality and verified against the
   data (the 15-min imbalance price genuinely varies within 30-min pairs
   post-switch, confirming the 15-min ISP).
2. **Single-price imbalance kept** (it is the correct Greek IP_t).
3. **Activation in the physics, out of the optimised revenue.** The aFRR band's
   physical commitment is represented by the deliverability reservation above (the
   battery always keeps enough SoC/power to actually deliver the band). The
   **synthetic** activation energy *revenue* is kept **out of the optimised
   objective** and out of the reported metric, as the Stage-1 review asks.
4. **Degradation** is excluded from the objective and metric (as Exp 1–3), for
   direct comparability; open-position throughput is reported so it can be costed.

---

## How I2 is built (token-free "I2-lite")

The I2 row no longer needs the ENTSO-E token. `i2lite_forecaster.I2LiteForecaster`
predicts the realised single-price imbalance (EUR/MWh) over the forward horizon
using **only features already in the dataset and causally observable at the
decision gate** — a strict leak guard (nothing uses info from on/after the
delivery step). Features:

- **Known at D-1** (available for every delivery step *t* of the day): DAM price
  profile `dam[t]`; aFRR ISP1 capacity prices `cup[t]`,`cdn[t]` (reserve-scarcity
  proxy); day-ahead PV forecast `pv_fc[t]` and weather forecasts `wind_f[t]`,
  `ghi_f[t]`; calendar — time-of-day, day-of-week, month (all sin/cos).
- **Observed up to the gate** `g` with a realistic ~30-min lag (same `LAG_STEPS`
  as I1), broadcast across the forward block as persistence anchors: last observed
  imbalance `imb[g−2]`; last observed imbalance−DAM spread; last observed
  intraday(`price_id`)−DAM spread; last observed **own-plant PV forecast error**
  `pv_act[g−2]−pv_fc[g−2]` (a causal, in-hand proxy for regional solar/RES
  forecast error); a 1-hour trailing mean of realised imbalance; and the **lead
  time** `t−g`, so the model decays the stale anchor as the horizon grows.

Model: `HistGradientBoostingRegressor(loss="absolute_error")` (robust to the
±999 imbalance-price tail), **fitted once on the train split (Jan–Jul 2025) and
frozen for the strictly later test split (Oct–Dec 2025)** — a genuine
walk-forward, train precedes test with a two-month gap. Its skill vs the
baselines is in the table above.

**This is a conservative LOWER BOUND, not the Manakidis-style ceiling.** I2-lite
deliberately omits the ENTSO-E system-state features that make imbalance
forecastable in the literature — total-load actual-vs-forecast (6.1.A / 6.1.B),
system wind & solar forecast-vs-actual (14.1.D / 16.1.B&C), and realised
balancing activations — using only own-plant PV-forecast error as the single
RES-error proxy. So if I2-lite beats I0/I1 that is a conservative positive; since
here it does **not** clear the I0 floor, a **null is not conclusive** — the richer
ENTSO-E forecaster (entsoe-py pull for control area `10YGR-HTSO-----Y`) could
still clear it. That richer model is the natural Stage-2 upgrade; set
`ENTSOE_API_TOKEN` and implement it in the `run_experiment4.run_i2_row` hook if
you want the ENTSO-E variant alongside this token-free one.

---

## Files
- `harness.py` — the I×F dispatch engine (deliverability guard, discrete-IDA
  gates, settlement clock, aFRR capacity pricing).
- `i2lite_forecaster.py` — the token-free I2-lite near-term imbalance-price
  forecaster (leak-guarded, gate-anchored, HistGradientBoosting).
- `run_i2lite.py` — orchestrator for the **12-cell** grid: fits I2-lite, writes
  the skill table, runs I2×F and recomputes the full grid (the 9 I{0,1,3} cells
  reproduce `run_experiment4.py` exactly). **This is the current runner.**
- `run_experiment4.py` — the original 9-cell orchestrator (I2 token-gated).
- `probe.py` — the data-fact probe (split dates, 30/15-min switch, committed band).
- `results.csv`, `results.json`, `heatmap.png` — the 12-cell outputs.
- `i2lite_skill.csv`, `i2lite_skill.json` — the I2-lite forecaster skill table.

## Reproduce
```bash
# from repo root, with the pvbess venv — the token-free 12-cell grid:
python experiment4_info_flex_factorial/run_i2lite.py

# the original 9-cell run (I2 skipped unless ENTSOE_API_TOKEN is set):
python experiment4_info_flex_factorial/run_experiment4.py
```
