# Experiment 17A — differentiable local decision-focused MLP training

This is the first differentiable training stage. It updates **all actual MLP
weights and biases**, not model gains. It is not yet a differentiable native
multi-step MPC or full closed-loop profit gradient.

## Commands (from pv_bess)

```powershell
python experiment14_hierarchical_value/train_17.py --models outputs/exp15e_strong_cycling --out outputs/exp17_mlp
python experiment14_hierarchical_value/run_16b.py --models outputs/exp17_mlp/supervised --out outputs/exp17_supervised_eval --fixed-all --confirm-per-month 2
python experiment14_hierarchical_value/run_16b.py --models outputs/exp17_mlp/decision_focused --out outputs/exp17_dft_eval --fixed-all --confirm-per-month 2
```

All output directories must be new. No extra software dependencies beyond
the existing numpy/pandas environment; native evaluation still needs the
original optimizer stack.

## Training

- Three 16/8-hidden-unit tanh MLPs, normalized inputs with imputation fitted
  on March–June only; July is early stopping, August–September is evaluation,
  October–December untouched. No realized future data used as input.
- V1/V3 predict decreasing marginal slopes on the original SOC knots,
  via a differentiable softplus parameterization, clipped to ±0.5 EUR/kWh.
  Concavity is a modeling assumption for the differentiable training
  version; exact archived labels may be nonconcave.
- Phase 1 estimates the full relative continuation curve. Phase 2 directly
  differentiates through a reduced 1-D regularized terminal inventory
  optimization: maximize V(e) - price*(e-e_ref) - rho/2*(e-e_ref)^2.
  Marginal opportunity prices are a fixed illustrative grid, not actual
  future market prices. Regret is measured against the archived realized
  value curve, solving the same local optimization. The optimizer is
  differentiable within segments; active-set switches use a piecewise
  subgradient. The analytic solution avoids new solver dependencies.
- V2 trains a scalar MLP with a smooth ranking objective on matched D1
  variants, ranking approximate known forecast DAM/capacity cash plus
  downstream value. Known cash is estimated from quarter-mean D1 forecast
  summaries, so this is not the exact deployed candidate objective; its
  terminal-inventory term is not included in this ranking surrogate.
- Direct Adam updates to MLP parameters, with supervised anchoring and
  regularization. Early stopping uses July decision regret plus a MAE term.
  The validation outcome is never used for parameter selection.

## Deployment and next step

The two model bundles implement the same NumPy inference used in training.
`--fixed-all` runs each model at unit gain and zero slope shifts, with no
further gain tuning. Physical feasibility, backed trades, reserve delivery
and native cash remain unchanged. Compare identical dates/seeds in the two
outputs against their common zero-gain teacher.

Local offline training/analytical gradient tests and serialized inference
parity were run on the Exp15E archive. Full native closed-loop evaluation
has not yet been executed. Decision regret here is a **surrogate**, not
native realized profit. A later stage should differentiate through a
multi-step convex SIDC–RT/D1 approximation using causal horizon contexts
and native-validated rollouts; do not present this reduced layer as that
full differentiable MPC experiment.
