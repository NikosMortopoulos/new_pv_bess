# Experiment 1 — Flexibility-value ceiling test

**Question.** Does *reserving* battery flexibility at D-1 (instead of committing it all into
the day-ahead plan) raise realized profit when an in-day layer exploits the reserved headroom
with **perfect foresight**? This is a **ceiling / necessary-condition** test: perfect foresight
is used on purpose. If reserving flexibility cannot help even with a perfect in-day oracle, then
a stochastic D-1 + realistic in-day stack cannot help either. If it *does* help here, that is a
necessary (not sufficient) condition for the stochastic-D-1 idea to be worth building.

Fixed settings: **Task T1-Nominal, test split, activation seed 0, soc_init 0.5**, protocol
`configs/journal.yaml` (rev1). 91 test days. No repo source file was modified — the code here
only imports the repo API.

Run: `python experiment1_flexibility_value/flex_experiment.py` (external venv
`C:\Users\nickm\pvbess_venv`).

---

## The flexibility knob `f`

`f ∈ {0.0, 0.1, 0.2, 0.3, 0.4, 0.5}` = the fraction of the battery's usable **energy** and
**power** withheld from the D-1 commitment and reserved for in-day use.

- The shared D-1 commitment QP (`DayAheadOnlyAgent._build_d1_plan`) is solved with the battery's
  usable energy **and** power scaled to `(1-f)` of nominal. This yields the committed DAM
  schedule `S_f` and the committed battery plan `p_plan`.
- The reserved `f·(energy, power)` is available only to the in-day dispatcher.
- `f = 0` ⇒ the full battery is committed at D-1 and the in-day layer has no freedom ⇒ current
  behaviour (reproduces the DA-ONLY baseline).

Battery: `e_max = 1075 kWh`, `P = 373 kW`, `soc ∈ [0.05, 0.95]` ⇒ usable `= 967.5 kWh`,
`η = 0.97`, `loss = 1%`, grid export/import cap `= 373 kW`, `c_thr = 0` (no degradation cost on
T1-Nominal, so the degradation term is identically zero here).

---

## Method

### D-1 commitment (per day)
The env is reset for the day (seed 0, soc 0.5) to obtain the D-1 observation, then the shared QP
is solved with a **scaled copy** of the battery config (`e_max_kwh`, `p_pcs_kw`, `aux_kw` all ×
`(1-f)`; `soc_min/soc_max` fractions unchanged, so usable energy and power both scale by
`(1-f)`). The QP runs in its `da_plant_consistent=True` form (protocol rev1), where the schedule
is *balanced*: `S_f = planned metered injection`, so delivering the plan exactly gives zero
planned imbalance. The QP's own AC battery trajectory `p_plan = p_dis − p_ch` is kept.

Validation: at `f = 0` (scale 1.0) the reconstructed DAM revenue `k·Σ price_dam·S_f` equals
DA-ONLY's `dam_eur` **exactly** (308.03 on test day 0), confirming the commitment is the genuine
shared D-1 plan.

### In-day perfect-foresight dispatch (LP)
For a fixed commitment and a continuous battery the in-day problem is a **linear program** (not a
MILP). It is solved with `cvxpy` + CLARABEL; every day solves in well under a second (~0.08 s).

A *reserved battery* of usable energy `f·usable` and power `f·P` is dispatched with perfect
foresight of the **realized** PV (`env._pv_act`) and **realized** imbalance price (`env._imb`),
read exactly as the oracle reads them. Decision variables over the 96 steps: reserved
charge/discharge `q_ch, q_dis ≥ 0` (`q = q_dis − q_ch`), reserved energy store `er`, and the grid
split `exp, imp ≥ 0`, curtailment `curt ≥ 0`.

```
er[0]   = f·(soc0 − soc_min)·e_max                     # reserved share of the initial energy
er[t+1] = sd·(er[t] − (dt/η)·q_dis[t] + (dt·η)·q_ch[t]) # same balance the oracle/QP use
0 ≤ er ≤ f·usable
q_dis + q_ch ≤ f·P                                     # reserved power band
exp − imp = PV_realized + p_plan + q − curt            # grid node
exp ≤ export_cap,  imp ≤ import_cap,  curt ≤ PV_realized
metered = (1−loss)·exp − (1+loss)·imp
maximize  k · Σ price_imb[t] · metered[t]              # k = dt/1000
```

`p_plan` (the committed battery) is fixed; only the reserved `q` is free. At `f = 0` there is no
reserved store and `q ≡ 0`: the committed plan is executed and curtailment is the minimum needed
to respect the export cap (no discretionary in-day curtailment at `f=0`).

### Profit metric (full benchmark settlement, comparable to the anchors)
Per day:

```
profit = DAM(S_f)  +  imbalance(metered − S_f)  +  aFRR_baseline  −  degradation(=0)
```

- `DAM(S_f) = k·Σ price_dam·S_f` and `imbalance = k·Σ price_imb·(metered − S_f)` use the env's
  own settlement convention (`models/settlement.py`: single imbalance price, imbalance on
  `metered − scheduled`). **Confirmed single (not dual) imbalance price.**
- `aFRR_baseline` (capacity **+** activation) is taken from the **DA-ONLY run through the env**
  (`run_episode`, seed 0) for that day, and is **identical for all `f`** — this holds the aFRR
  capacity offer at the baseline policy so the curve isolates the value of **energy** flexibility.
  aFRR is ~160 EUR/day of the profit, so it is held constant rather than re-optimized.

---

## Resolved ambiguities / modelling choices

1. **"Reserved for in-day use" = a separate `f`-sized battery layered on the committed plan.**
   The in-day dispatcher controls only the reserved `f·(energy,power)`, redispatching *on top of*
   the committed `(1-f)` plan. The alternative reading — the in-day layer re-optimizes the *whole*
   physical battery honoring the committed schedule — would make `f=0` already near-oracle and
   would not reproduce the DA-ONLY anchor. The layered reading is the one that makes `f=0` = current
   behaviour, as the brief requires, and makes `f` a clean monotone knob.

2. **The relevant ceiling is the UNCONSTRAINED oracle (U ≈ 1230), not ORACLE-DELIVER (≈557).**
   The whole premise of the experiment is that the reserved battery *carries imbalance* — it
   deviates from the committed schedule to exploit realized imbalance prices with perfect
   foresight. ORACLE-DELIVER (`U_D`, 554.6 EUR/day) is the oracle *forbidden* to carry imbalance,
   so it is **not** an upper bound for this experiment. The unconstrained perfect-foresight oracle
   `U` (≈1230 EUR/day on this split) is the true ceiling; every point on the curve stays well
   below it. The curve crossing 557 is therefore expected, not a bug.

3. **aFRR held fixed at the DA-ONLY offer** (per the brief) and taken straight from the env
   settlement, so the aFRR number is realistic and the same at every `f`.

4. **Discretionary in-day curtailment is allowed for `f>0`** (the oracle allows free PV
   curtailment, so it is part of the physical ceiling). It is disabled at `f=0` so the baseline
   point is a faithful "execute the committed plan" reference. A `--no-discretionary-curt` flag
   exists to check sensitivity.

5. **`f=0` is "execute the committed plan with no real-time tracker"**, whereas DA-ONLY runs an
   RBC real-time tracker. This is why `f=0` (375.7) sits a few EUR above DA-ONLY (371.0): the
   committed plan's forecast-error imbalance is settled at realized prices with no tracker trying
   to null it out. The 1.3% gap is well within "roughly reproduces".

---

## Sanity anchors (checked)

| Quantity | Known value | This experiment | OK? |
|---|---|---|---|
| DA-ONLY, test, seed 0 | ~371 EUR/day | 371.04 (recomputed) | ✓ |
| `f=0` point | ≈ DA-ONLY | 375.7 (+1.3%) | ✓ |
| DAM revenue at `f=0` | DA-ONLY `dam_eur` | matches exactly (day 0: 308.03) | ✓ |
| ORACLE-DELIVER `U_D` | ~557 EUR/day | 554.6 (recomputed) | ✓ (reference only; see note 2) |
| Unconstrained oracle `U` | — | ≈1230 EUR/day (true ceiling) | curve stays below ✓ |

Nothing was wildly off, so the curve is reported rather than flagged.

---

## Result

| f | mean profit [EUR/day] | DAM | aFRR (fixed) | imbalance (in-day) | reserved throughput [kWh/day] |
|----:|----:|----:|----:|----:|----:|
| 0.0 | 375.7 | 206.7 | 159.6 | 9.3 | 0 |
| 0.1 | 424.4 | 197.1 | 159.6 | 67.7 | 612 |
| 0.2 | 458.7 | 187.1 | 159.6 | 111.9 | 1219 |
| 0.3 | 492.7 | 177.0 | 159.6 | 156.1 | 1821 |
| 0.4 | 526.5 | 166.9 | 159.6 | 200.0 | 2415 |
| 0.5 | 559.9 | 156.6 | 159.6 | 243.7 | 2998 |

![profit vs flexibility](profit_vs_flexibility.png)

- **Profit rises monotonically with `f`** across the whole swept range, **with no interior peak**:
  the maximum in `[0, 0.5]` is at the edge, `f = 0.5` (≈560 EUR/day, +50% over the `f=0`/DA-ONLY
  baseline). The curve is still climbing at `f = 0.5`, so the optimum is at or beyond the top of
  the tested range.
- The gain comes **entirely from the imbalance leg** (+9 → +244 EUR/day), funded by the reserved
  battery deviating from the committed schedule into high-|price| imbalance intervals with perfect
  price foresight. Committed DAM revenue falls (207 → 157) as less battery is sold day-ahead, but
  the imbalance gain dominates roughly 5:1.
- The relationship is close to **linear** in `f` (each 0.1 of reserved flexibility is worth
  ~37 EUR/day here), i.e. the reserved battery's marginal value is roughly constant over `[0,0.5]`
  — consistent with a perfect-foresight arbitrageur that is not yet energy-constrained.

## Interpretation / caveat

Under **perfect foresight**, reserving flexibility clearly and monotonically raises realized
profit, so the necessary condition is satisfied: there **is** headroom that a smarter-than-commit
in-day layer could capture, and it is large (up to ≈+190 EUR/day at `f=0.5`). **But** essentially
all of that value is imbalance arbitrage that assumes perfect knowledge of the realized imbalance
price — the same mechanism that makes the unconstrained oracle (`U≈1230`) so far above
ORACLE-DELIVER (`557`). This is a **ceiling**, not an achievable number: it quantifies the prize,
not the delivery. The follow-up question (whether a *stochastic* D-1 + a *realistic* in-day
controller with imperfect price forecasts can realize a meaningful fraction of this) is **not**
answered here and is the natural next experiment.
