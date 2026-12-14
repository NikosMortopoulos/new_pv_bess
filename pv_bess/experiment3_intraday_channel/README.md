# Experiment 3 — the intraday-market (`price_id`) channel

**Question.** Experiments 1–2 arbitraged the reserved flexibility against the **imbalance**
price `pi_IMB`, which the benchmark says is *never observable in-day* — so only ~⅓ of the
perfect-foresight ceiling survived a realistic forecast (Exp 2). But the **continuous
intraday-market price `price_id`** (HEnEx SIDC) **is** revealed within the day. Does
arbitraging `price_id` — through the genuine rev1 settlement leg — offer a *capturable*
in-day value channel, and does its **observability** let a realistic causal policy bank more
of the ceiling than the imbalance channel did?

Everything is held identical to Exp 1/2 so the channels compare directly: **T1-Nominal, test
split (91 days, Oct–Dec 2025), activation seed 0, `soc_init = 0.5`, aFRR held at the DA-ONLY
baseline per day, perfect PV in dispatch, LP/continuous**. No repo source is modified; the code
here imports the repo API and reuses `experiment1_flexibility_value/` (`build_scaled_plan`) and
the Exp-1/2 reserved-battery LP machinery.

---

## Part 0 — Settlement inspection (is `price_id` a *real* rev1 channel?)

**Yes.** `pv_bess_gym/models/settlement.py :: settle_energy_layers` settles three energy legs:

```
scheduled_signed = dam_position + id_adjustment          # final commercial position
dam_eur       = dam_kwh       * price_dam
id_eur        = id_adjustment_kwh * price_id              # <-- the intraday leg, at price_id
imbalance_eur = (metered - scheduled) * price_imb         # deviation from the final schedule
```

So an **intraday position adjustment is settled at `price_id`**, as its own leg — it is *not*
merely a re-scheduling layer whose deviations fall through to the imbalance price. The existing
`..._da_mpc_id_rt` agent already trades this leg (`_solve_intraday_mpc`: `revenue = price_id ·
id_adjustment`). **`price_id` is therefore a genuine rev1 settlement channel, not an extension.**

**How we monetise it.** We route the reserved battery's in-day deviation `δ = metered − S_f`
through the id leg (declare `id_adjustment = δ`), so it earns `price_id · δ` while the battery
physically delivers it and the imbalance leg stays ~0:

```
id_channel_eur = Σ_t (dt/1000) · price_id[t] · (metered[t] − S_f[t])
```

This is structurally **Exp 1/2's reserved-battery LP with `price_id` substituted for `pi_IMB`**
as both the decision price and the settlement price — so ceiling/floor/capture are directly
comparable. (The same physical deviation could instead be settled at `pi_IMB` via the imbalance
leg — that is exactly Exp 2; a rational operator takes whichever leg pays more, slot by slot. We
route everything through the id leg to *isolate* the `price_id` channel.)

---

## Part A — characterizing `price_id` and its in-day forecastability

### `price_id` is a distinct, real series that tracks DAM closely (test split)

| series | mean | std | min | max |
|---|---:|---:|---:|---:|
| DAM | 110.1 | 53.5 | −4.8 | 561 |
| **price_id** | 110.6 | **55.0** | −51 | 554 |
| imbalance | 110.4 | **122.5** | −50 | 1000 |

- **Not the synthetic proxy.** `price_id` does **not** equal the `0.65·DAM + 0.35·imb` blend the
  repo warns about (`data/provenance.py`): 0% of slots match (mean residual 23 €/MWh). It is a
  distinct series.
- **It tracks DAM.** `corr(price_id, DAM) = 0.96`; best linear fit `price_id ≈ 0.96·DAM + 0.03·imb`
  (R²=0.93). The genuinely *in-day* signal is the **spread** `s = price_id − DAM` (std **15.2**
  €/MWh). All forecasters are therefore **DAM-anchored**: they predict the spread and add it to
  the DAM curve (DAM is published D-1 ≈14:20; the spread is what the intraday market reveals).
- Within-day volatility of `price_id`: mean std **45** €/MWh, mean range **195** €/MWh — a real
  intraday shape to arbitrage, but most of it is the (D-1-known) DAM shape.

### Causal forecast skill on the TEST split (realized `price_id` std = 55.1; spread std = 15.2)

Two complementary views. **(A)** the *day-start full-day profile* (decision at the day's start,
D-1 info) scored over all 96 slots — directly comparable to Exp 2 and dispatch-relevant via
Kendall-τ (within-day rank order). **(B)** *horizon-h one-shot* skill pooled over all test slots —
the forecast of `price_id[u]` made `h` steps (×15 min) earlier, showing how observability helps
near-term.

| forecaster | profile MAE | profile **τ** | h1 MAE / R² | h4 MAE / R² | h16 MAE / R² |
|---|---:|---:|---:|---:|---:|
| persist_price (flat last price) | 36.4 | — | 12.8 / +0.85 | 21.4 / +0.60 | 53.0 / −0.73 |
| persist_spread (DAM + last obs. spread) | 9.96 | 0.798 | 6.2 / **+0.966** | 8.8 / +0.94 | 12.5 / +0.90 |
| climatology (DAM + TRAIN slot spread) | 9.73 | 0.793 | 9.7 / +0.92 | 9.8 / +0.93 | 10.4 / +0.93 |
| learned GBT (AR-X spread) | 9.82 | 0.794 | 6.2 / **+0.965** | 8.8 / +0.94 | 12.3 / +0.90 |

**`price_id` is highly forecastable in-day — the opposite of imbalance** (Exp 2: `pi_IMB` best
R² ≈ 0.04). Reasons: it is DAM-anchored (DAM fully known D-1) **and** observable (today's realized
`price_id` is seen as it trades). The dispatch-relevant rank order is strong (**τ ≈ 0.79**) and is
already supplied by the DAM shape alone — climatology (D-1 info only) matches the observability-
using forecasters on the full-day profile. Observability helps mainly at **short horizons** (h=1:
R² 0.966 for persist/learned vs 0.924 for climatology), i.e. nowcasting the current spread.

---

## Part B — capture test (reserved-flexibility battery, f ∈ {0.3, 0.5})

`capture = (policy − floor) / (perfect − floor)`. **perfect** = open-loop LP with perfect
`price_id` foresight (ceiling). **floor** = reserved battery idle (no intraday trade).
**clim / persist / learned** = the three causal policies (clim uses only D-1 info and is a fixed
within-day profile, so its receding solution equals the open-loop LP — the Exp-2 equivalence;
persist and learned are genuine receding-horizon MPCs that *use* the observed `price_id`).
`perfect_dam` is a diagnostic: arbitrage the reserved battery on the **known DAM shape** only
(decide against DAM, settle at `price_id`) — it isolates how much of the ceiling is DAM-shaped
value reachable at D-1.

### Results (EUR/day, 91 test days)

| f | perfect (ceiling) | floor | ceiling gain | **perfect_dam** | clim | persist | learned |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.3 | 411.17 | 342.89 | 68.28 | 405.33 | **405.99** | 405.72 | 404.97 |
| 0.5 | 435.43 | 322.49 | 112.94 | 427.21 | **427.93** | 425.19 | 425.21 |

| f | clim capture | persist capture | learned capture | DAM-shape capture | **spread-only in-day value** |
|---:|---:|---:|---:|---:|---:|
| 0.3 | **92.4 %** (+63.1) | 92.0 % (+62.8) | 90.9 % (+62.1) | 91.4 % | **+5.8 €/day** |
| 0.5 | **93.4 %** (+105.4) | 90.9 % (+102.7) | 90.9 % (+102.7) | 92.7 % | **+8.2 €/day** |

![capture](capture_id.png)

### For comparison — the Exp-2 imbalance channel (restated)

| f | imbalance ceiling gain | imbalance learned capture | imbalance learned captured |
|---:|---:|---:|---:|
| 0.3 | 146.6 | **32.6 %** | +47.7 €/day |
| 0.5 | 234.2 | **34.0 %** | +79.6 €/day |

---

## Read

1. **The observable intraday price is a highly capturable channel — ~92 % of its ceiling vs ~33 %
   for the imbalance price.** A plain **DAM + climatological-spread** policy banks **+63 €/day
   (f=0.3)** and **+105 €/day (f=0.5)** — *more realized value than the imbalance channel's
   +48/+80*, even though the imbalance *perfect* ceiling is far larger (its prize is bigger but
   almost unreachable because `pi_IMB` is unforecastable). For a realistic controller, **`price_id`
   is the better channel to target.** This is the concrete answer to "can SIDC add real value?":
   yes — the *intraday market*, not the imbalance price, is the realistic route to the reserved-
   flexibility value, precisely because it is observable and DAM-anchored.

2. **…but almost all of that value is DAM-shaped, i.e. reachable at D-1.** `perfect_dam` shows the
   known DAM shape alone reaches **91–93 %** of the ceiling. The genuinely *in-day-only*,
   spread-driven increment is tiny: **+5.8 €/day (f=0.3)** and **+8.2 €/day (f=0.5)** — ~1–2 % of
   daily profit. The reserved battery is mostly doing *deferred DAM arbitrage* through the id leg,
   not discovering new intraday money.

3. **Observability of `price_id` adds essentially nothing at the dispatch level.** clim (D-1 info
   only) ≥ persist ≈ learned (which use the realized intraday price). Chasing the observed spread
   intraday is, if anything, marginally worse (noise), exactly as in Exp 2 (clim ≈ learned). **A
   simple, robust DAM+climatology in-day policy captures the whole channel** — a learned/RL policy
   has almost no headroom over it on *price* alone.

**One-line read vs the imbalance channel.** The observable `price_id` channel is ~92 % capturable
and nets **more realized €/day** (+63/+105 vs +48/+80) than the unforecastable imbalance channel
(~33 %) — but ~92 % of it is DAM-shaped value already reachable at D-1, so the purely in-day prize
a learned policy could add over a DAM+climatology MPC is only **~6–8 €/day**.

### Implication for RL / a learned in-day tuner
`price_id` gives RL a *reliable, forecastable* signal to act on (τ≈0.79, R²≈0.9) — far friendlier
for stable learning than `pi_IMB` — but the incremental prize over a climatological MPC is small.
RL's edge, if any, would have to come from that ~6–8 €/day spread, from PV/SoC coupling, or from
jointly optimising the id **and** imbalance legs slot-by-slot (take the better-paying leg), not
from the price signal alone.

---

## Leakage guards & modelling flags

**Leakage guards**
- **Train precedes test in time** (TRAIN Jan–Jul, TEST Oct–Dec, Aug–Sep gap). The GBT is fit on
  TRAIN rows only and never refit on TEST; hyper-parameters are fixed a priori (early stopping on
  an internal TRAIN slice). Climatology is a fixed TRAIN map applied to TEST.
- **Causality of the observable signal.** Every in-day feature uses only strictly past slots: the
  observed spread enters as `s[u−1]` (and a backward rolling mean). DAM is legitimately known for
  the whole day at D-1. The receding MPC at step *t* may use `price_id` realized only up to `t−1`.
- The clim/perfect policies use a *fixed within-day* forecast, so their receding solution equals
  the open-loop LP (deterministic dynamics + fixed forecast — the Exp-2 equivalence); persist and
  learned are solved as true step-by-step receding-horizon MPCs.

**Modelling flags (these materially frame the numbers)**
- **`price_id` channel is genuine rev1** (Part 0): the id leg settles at `price_id`. We route the
  reserved battery's deviation through this leg and keep the imbalance leg ~0. **Not an extension.**
- **All policies price the deviation `metered − S_f` at `price_id`** (channel isolation), including
  the floor's small cap-curtailment residual. The capture fraction is differential in the floor, so
  this common-baseline choice does not bias it.
- **PV held at perfect foresight in all dispatch variants** (as in the Exp-1/2 ceiling), so capture
  isolates the *price* channel. Part of the f>0 gain over full D-1 commitment is PV foresight, not
  price — the `perfect_dam` diagnostic isolates the price-shape part (spread-only = +6–8 €/day).
- **aFRR held fixed** at the DA-ONLY per-day offer; **continuous (LP)** battery.
- The **learned MPC** uses a one-step GBT spread *nowcast persisted forward* (one GBT call/step),
  not a full iterated rollout — the DAM shape dominates the arbitrage decision, so this is adequate
  and keeps the receding MPC O(L) in model calls. The Part-A skill table's learned column uses the
  native one-step / direct-h GBT. Both are the same spread model used slightly differently.

## Files
- `forecast_id.py` — DAM-anchored spread forecasters (persist_price, persist_spread, climatology,
  learned GBT), causal skill evaluation, and forward-profile functions for the MPC.
- `dispatch_id.py` — reserved-battery dispatch against `price_id`: open-loop LP (perfect/clim),
  floor, and the receding-horizon MPC (persist/learned); all settled through the id leg.
- `run_experiment3.py` — orchestrator; writes `results.csv`, `results.json`, `capture_id.png`,
  and restates the Exp-2 imbalance capture for comparison.
