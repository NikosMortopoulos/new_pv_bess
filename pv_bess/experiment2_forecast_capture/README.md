# Experiment 2 — Forecast capture

**Question.** Experiment 1 showed a large *perfect-foresight* flexibility ceiling: reserving battery
headroom at D‑1 and arbitraging it in‑day with perfect knowledge of the realized imbalance price
(`pi_IMB`) lifts profit by up to **+184 EUR/day** at `f=0.5`. How much of that ceiling survives when
the in‑day dispatcher uses a **realistic `pi_IMB` forecast** instead of perfect foresight?

**Headline metric — capture fraction**, per reserved‑flexibility level `f`:

```
capture(f) = (forecast_profit(f) − floor_profit(f)) / (perfect_profit(f) − floor_profit(f))
```

- **perfect** — Experiment 1's reserved‑battery LP with perfect `pi_IMB` foresight (the ceiling).
- **forecast** — the reserved battery dispatched against a *predicted* `pi_IMB` profile, then settled
  at the *realized* `pi_IMB` through the env's own settlement.
- **floor** — the committed `(1−f)` plan executed with the reserved battery idle (no in‑day deviation).

Fixed settings (identical to Exp 1, so numbers are directly comparable): **Task T1‑Nominal, test split
(91 days, Oct–Dec 2025), activation seed 0, `soc_init = 0.5`**, aFRR held at the DA‑ONLY baseline per
day. Continuous (LP) dispatch. No repo source file is modified — the code here only imports the repo
API and reuses `experiment1_flexibility_value/` (`build_scaled_plan`, `inday_lp`).

Run (external venv `C:\Users\nickm\pvbess_venv`, needs `scikit-learn`):
```
python experiment2_forecast_capture/run_experiment2.py      # full pipeline
python experiment2_forecast_capture/forecast.py             # forecaster skill only
```

---

## Part A — the `pi_IMB` forecaster

### The binding constraint: imbalance price is *not* published in‑day
The env's information filter (`envs/information.py`) is explicit:

> `"imbalance": "IPTO IMBABE weekly file, published days after the delivery week: never observable in-day"`

So a realistic controller **cannot** see the realized imbalance price of the current (or next) step.
The raw data confirm it: `data/raw/admie/*_IMBABE_*.xlsx` are **weekly** files (Monday‑dated), and
`data/processed/publication_times_2025.csv` carries publication times for DAM/IDA1‑3/ISP1 but **none
for imbalance**. Any forecaster that leans on *recent* realized `pi_IMB` is therefore exploiting a
publication lag, and must respect it or it leaks.

**Publication‑lag model (documented assumption).** The IMBABE file for an ISO delivery week
(Mon–Sun) is treated as published `PUB_DELAY_DAYS = 2` days after the week ends (Tuesday 00:00 of the
following week). At the decision time for delivery day *d* (D‑1), only imbalance values whose week was
already published are usable — i.e. roughly the prior‑to‑last completed week, **~1–2 weeks stale**.
The result is insensitive to the exact delay within a week or two, because the useful forecasters lean
on train‑climatology and the DAM price, not on fresh imbalance persistence (see skill table).

### Exact information set (decision time = D‑1 of the delivery day)
Because nothing about day *d*'s `pi_IMB` is published intraday, the forecast profile for a day is
**fixed at the day's start** (no intraday horizon decay). Each slot's forecast may use only:

| Signal | Source | Availability |
|---|---|---|
| DAM price of the slot | `env._dam` | HEnEx DAM, published D‑1 ≈14:20 ✓ |
| PV forecast of the slot | `env._pv_fc` | D‑1 short‑lead weather forecast ✓ |
| time‑of‑day (slot 0–95, sin/cos) | timestamp | deterministic ✓ |
| calendar (day‑of‑week, month, weekend) | timestamp | deterministic ✓ |
| lagged realized `pi_IMB` | `env._imb`, **weekly‑lag gated** | only weeks published before day *d* |
| train‑split `pi_IMB` climatology (per slot, per slot×weekend) | TRAIN only | causal — TRAIN wholly precedes TEST |

### The three forecasters (skill ladder)
1. **Persistence** — seasonal‑naive: the last *published* realized `pi_IMB` at the same time‑of‑day
   slot. With the weekly lag this value is ~1–2 weeks old.
2. **Climatology** — mean realized `pi_IMB` per time‑of‑day slot over the **TRAIN** split.
3. **Learned GBT** — `HistGradientBoostingRegressor` (absolute‑error loss, early stopping on a TRAIN
   validation slice), fit on **TRAIN** rows only, applied walk‑forward on TEST with causal features.

### Leakage guards
- TRAIN (Jan–Jul) wholly precedes TEST (Oct–Dec); an Aug–Sep gap sits between, so TEST lag‑features
  always have genuinely published history.
- Every lagged‑imbalance feature is gated by the weekly publication cut‑off (per target day).
- The GBT is fit on TRAIN targets only; it is never refit on TEST targets, and hyper‑parameters are
  fixed a priori (early stopping uses an internal TRAIN split, never TEST).
- Climatology is a fixed TRAIN map applied to TEST.

### Skill on the TEST split (91 days × 96 = 8 736 steps; realized `pi_IMB` std ≈ 122 EUR/MWh)

| Forecaster | MAE [EUR/MWh] | RMSE | R² |
|---|---:|---:|---:|
| Persistence (weekly‑stale) | 92.3 | 151.4 | **−0.53** |
| Climatology (train, per slot) | 75.6 | 119.9 | +0.042 |
| Learned GBT | **73.2** | 120.3 | +0.036 |

**`pi_IMB` is close to unpredictable day‑ahead.** Even the learned model reaches only **R² ≈ 0.04**;
it beats slot‑climatology by ~3% on MAE and ties it on R². Persistence is *worse than the mean*
(R² < 0) because the only realized imbalance a controller may legally see is a week or two old and the
signal is highly volatile with spikes to ~1000 EUR/MWh. Both horizons the brief asks about — the
next 15‑min step and the receding‑horizon aggregate — **coincide here**: since no imbalance price is
published within the day, there is no information gain from a shorter horizon, so a single profile
serves every step. The table is that one profile evaluated over all test steps.

---

## Part B — realistic dispatch and capture

For each `f ∈ {0.3, 0.5}` and each test day: build the committed `(1−f)` D‑1 plan (`S_f`, `p_plan`);
then dispatch the reserved `f·(energy, power)` battery three ways and settle each at the realized
imbalance price via the env convention (single price on `metered − scheduled`).

**Receding‑horizon = open‑loop here (verified).** The forecast profile is fixed within the day, PV is
held at perfect foresight exactly as in the Exp‑1 ceiling (we vary **only** the price signal), and the
reserved‑battery dynamics are deterministic. A stepwise receding‑horizon loop that re‑solves `[t, L)`
each step with the same forecast therefore yields the open‑loop full‑day LP solution. Confirmed on a
sample: `|open‑loop − receding| ≤ 0.03 EUR/day` (exactly 0 on non‑degenerate days). We report the
single open‑loop LP against the forecast, settled at realized prices.

### Results

| f | perfect (ceiling) | floor | ceiling gain | forecaster | forecast profit | captured | **capture** |
|---:|---:|---:|---:|---|---:|---:|---:|
| 0.3 | 492.71 | 346.12 | 146.59 | persistence | 349.32 | +3.20 | **2.2%** |
| 0.3 | 492.71 | 346.12 | 146.59 | climatology | 394.39 | +48.27 | **32.9%** |
| 0.3 | 492.71 | 346.12 | 146.59 | **learned GBT** | 393.84 | +47.71 | **32.6%** |
| 0.5 | 559.88 | 325.70 | 234.18 | persistence | 350.23 | +24.53 | **10.5%** |
| 0.5 | 559.88 | 325.70 | 234.18 | climatology | 405.59 | +79.89 | **34.1%** |
| 0.5 | 559.88 | 325.70 | 234.18 | **learned GBT** | 405.27 | +79.57 | **34.0%** |

(all EUR/day; `perfect` reproduces Exp 1's 492.7 / 559.9 exactly, confirming the shared machinery.)

![capture](capture.png)

---

## Read

**A realistic imbalance‑price forecast captures about one third of the perfect‑foresight ceiling** —
≈33% (+48 EUR/day) at `f=0.3` and ≈34% (+80 EUR/day) at `f=0.5` using the learned forecaster. That is
a meaningful, real slice — but roughly two thirds of the Exp‑1 prize evaporates once perfect price
knowledge is removed.

Three things stand out:

1. **The bottleneck is price predictability, not dispatch.** The dispatcher is a clean LP; what caps
   the capture is that `pi_IMB` is near‑unforecastable day‑ahead (R² ≈ 0.04). A controller can bank the
   *average* daily shape of the imbalance spread but cannot anticipate the volatility/spikes that make
   the perfect‑foresight ceiling so high.
2. **Climatology ≈ the learned GBT (≈33–34%).** The GBT's small MAE edge does not convert into extra
   captured value: for arbitrage what matters is the *relative* within‑day ordering of prices, and
   the train‑slot climatology already captures that systematic shape. The incremental, day‑specific
   signal the GBT adds is essentially noise at the profit level. **This says a simple, robust
   climatological in‑day policy is about as good as a trained model here** — a useful practical result.
3. **Persistence is nearly worthless (2–10%)** — a direct consequence of the weekly publication lag:
   the freshest imbalance a controller may legally use is ~1–2 weeks old, and that stale value is a
   poor guide to a volatile signal.

### Caveats / modelling choices that materially affect the number
- **PV is held at perfect foresight in all three dispatch variants** (as in the Exp‑1 ceiling), so the
  capture fraction isolates the effect of the *price* forecast alone. Degrading PV foresight too would
  only lower capture further — this is the optimistic bound for a realistic price forecast.
- **Floor vs the +184 headline.** The capture denominator uses `perfect − floor` at the *same* `f`
  (floor = reserved battery idle on the `(1−f)` commitment: 346/326 EUR/day). This differs from Exp 1's
  "+184" headline, which is `perfect(0.5) − f0‑point(375.7)` where `f=0` commits the *full* battery.
  Measured against that headline, the learned forecast's realized gain over the DA‑ONLY/`f0` level is
  +34 EUR/day (f=0.5) — the capture‑fraction framing above (34% of the 234 EUR/day same‑`f` ceiling) is
  the brief's definition and the cleaner isolation of in‑day dispatch skill.
- **aFRR held fixed** at the DA‑ONLY per‑day offer (identical for all `f` and all variants), so the
  comparison isolates energy‑flexibility value, exactly as Exp 1.
- **Publication lag `PUB_DELAY_DAYS = 2`** is an assumption (weekly IMBABE batch). The two useful
  forecasters do not depend on it; only persistence does, and it is already near the floor.

### Leakage risk flag
The one genuine leakage risk — using realized imbalance that would not yet be published — is handled
by the weekly‑lag gate. If one *wrongly* let persistence see the immediately preceding realized
`pi_IMB` (no lag), its skill and capture would jump artificially; that is exactly the mistake the gate
prevents, and it is why persistence here is deliberately weak rather than deceptively strong.

## Files
- `forecast.py` — feature build, publication‑lag gating, the three forecasters, skill table.
- `dispatch.py` — floor and forecast‑driven LP dispatch (reuses Exp 1's `inday_lp` for the ceiling).
- `run_experiment2.py` — orchestrator; writes `results.csv`, `results.json`, `capture.png`.
- `results.csv`, `results.json`, `capture.png` — outputs.
