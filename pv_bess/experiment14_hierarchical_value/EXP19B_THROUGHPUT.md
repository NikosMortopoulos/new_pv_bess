# Experiment 19B — Throughput penalty sweep

This is a focused continuation of Experiment 19, with only strict adverse
pricing (epsilon = 5 EUR/MWh by default) and the original da-opt-mpc and
da-opt-id-mpc references.

Run from pv_bess:

```powershell
python experiment14_hierarchical_value/run_19.py --smoke --throughput-sweep 20 40 80 --out outputs/exp19b_throughput_smoke
python experiment14_hierarchical_value/run_19.py --seasonal --throughput-sweep 20 30 40 60 80 100 --out outputs/exp19b_throughput
```

The numbers specify the TOTAL internal RT throughput cost in EUR/MWh, including
the existing 20 EUR/MWh native degradation term. Extra regularization is the
specified total minus 20; the same extra is also added to the existing D-1
throughput coefficient. Both effective coefficients are logged separately.
Actual cash always includes only the real 20 EUR/MWh degradation; never the
synthetic extra regularizer. The original controller objective settings are not
changed by the sweep. The strict 20 case reproduces the previous zero-extra
19B configuration. Learned values remain disabled to isolate the cycling effect.

Each of the four blocks uses the original three consecutive days, seed 0 by
default, initial SOC 0.5 and SOC carry-over. Fit forecasts once per block;
evaluate each original benchmark once per block and seed. All options except the
extra cycling penalty are fixed across 19B variants. The sweep cannot be
combined with --variants, --cycling-penalty or --models. --epsilon may be set
for a separate sweep, but should stay at 5 for parity with Experiment 19.
Add --resume with identical arguments to skip finished season/seed/variant
blocks. The default retains counterfactual speculation diagnostics; if needed,
--no-reference-audit skips those extra solves and associated diagnostic metrics.

Output: summary.csv, seasonal_summary.csv, rollouts.csv, paired_comparison.csv
and paired_summary.csv. The paired comparisons use only matched season/seed
blocks (and also the 20-cost reference when present). During execution an
incomplete summary may contain unequal sample counts. Read final comparisons
only after manifest complete=true.
The output includes actual degradation-adjusted and inventory-adjusted cash,
throughput and capacity-normalized AC equivalent full cycles, curtailment,
reserve and feasibility diagnostics, and fixed-delivery/no-trade audit metrics.

The experiment is designed to find a profit/throughput trade-off, not maximize
profit under a fictitious degradation charge. Treat the results as retrospective
development evidence, not an independent held-out statistical result.


## Lightweight directional risk premiums

The strict synthetic floor stays at 5 EUR/MWh by default. Risk profiles add
alpha times expected adverse ID-relative spread and beta times 95% CVaR.
Profiles: mean10 (0.10, 0), mean25 (0.25, 0), mean50 (0.50, 0),
tail025 (0, 0.025), combined (0.10, 0.025). Strict is (0,0).

```powershell
python experiment14_hierarchical_value/run_19.py --smoke --throughput-sweep 20 40 --light-risk --risk-throughput 40 --out outputs/exp19_light_smoke
python experiment14_hierarchical_value/run_19.py --seasonal --throughput-sweep 20 30 40 60 80 100 --light-risk --risk-throughput 40 --out outputs/exp19_light_seasonal
```

With no names after --light-risk all five profiles are added. To select a subset,
use e.g. --light-risk mean10 mean25 combined. The risk-throughput totals must
be a subset of throughput-sweep so each risk variant has a matched strictly
adverse comparator. To study interactions at two costs, use
--risk-throughput 40 60. The two original benchmarks still run once per
season/seed. All sweeps use native 20 EUR/MWh degradation and the same fixed
terminal values, RT guard and forecast information. Risk premiums affect
controller optimization, not actual market settlement.

The seasonal example has six strict variants, five lightweight variants at
40 EUR/MWh, and the two original controllers, totaling 156 controller-days.
The paired summary compares light-risk variants with their matched strict
variant, the strict 20-cost reference (when included), and original benchmarks.
The manifest and summary record the numerical risk weights. Use a fresh
output folder because older manifests have a different runner hash.
