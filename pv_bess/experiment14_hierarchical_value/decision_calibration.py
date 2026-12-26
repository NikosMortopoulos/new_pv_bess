"""Small, auditable calibration layer for the Exp15E pretrained ridge models."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np


def load_models(folder):
    folder = Path(folder)
    read = lambda name: json.loads((folder / name).read_text(encoding="utf-8"))
    manifest = read("manifest.json")
    if not manifest["complete"] or not manifest["all_values"]:
        raise ValueError("An intact, completed Exp15E all-values run is required")
    models = {"midnight": read("models.json")["early48h"],
              "intraday": read("intraday_model.json"),
              "flex": read("d1_model.json")}
    keys = ("teacher", "degradation_eur_mwh", "cycling_penalty_eur_mwh",
            "feasibility_recovery", "seed_terminal_eur_kwh")
    for model in models.values():
        for key in keys:
            if model["teacher_settings"][key] != manifest[key]:
                raise ValueError(f"Model/manifest mismatch: {key}")
    return models, manifest


def predict(model, context):
    """Use training-only imputation and normalization serialized by Exp15."""
    x = np.array([context[k] for k in model["feature_names"]], dtype=float)
    if model.get("model_type") in ("mlp_concave","mlp_scalar"):
        # Serialized actual network weights; same normalization and nonlinear
        # decoder as the differentiable training runner.
        med, mean, scale = (np.asarray(model[k],float) for k in ("median","mean","scale"))
        z=np.clip((np.where(np.isfinite(x),x,med)-mean)/scale,-6.,6.)
        params=[np.asarray(p,float) for p in model["mlp_params"]]
        for j in range(0,len(params),2):
            z=z@params[j]+params[j+1]
            if j+2<len(params): z=np.tanh(z)
        if model["model_type"]=="mlp_concave":
            from differentiable_values import decode_curve
            z=decode_curve(z[None,:],np.asarray(model["soc_knots"])*model["energy_capacity_kwh"])[0][0]
        else:
            z=z*100.
        if not np.isfinite(z).all(): raise ValueError("Nonfinite MLP prediction")
        return z
    med, mean, scale = (np.asarray(model[k], float) for k in ("median", "mean", "scale"))
    z = (np.where(np.isfinite(x), x, med) - mean) / scale
    y = np.asarray(model["intercept"], float) + z @ np.asarray(model["coef"], float)
    if not np.isfinite(y).all():
        raise ValueError("Model produced a non-finite value")
    return y


def marginal(model, context, soc, capacity):
    """Symmetric local secant near SOC; exact derivative inside a linear segment.

    A bounded secant is used at knots/endpoints. This is a linear proxy for a
    potentially nonconcave continuation curve, not exact PWL optimization.
    """
    knots = np.asarray(model["soc_knots"], float)
    values = predict(model, context)
    if values.shape != knots.shape or capacity <= 0 or np.any(np.diff(knots) <= 0):
        raise ValueError("Invalid SOC value curve")
    center = float(np.clip(soc, knots[0], knots[-1]))
    lo = max(knots[0], center - .025)
    hi = min(knots[-1], center + .025)
    return float((np.interp(hi, knots, values) - np.interp(lo, knots, values)) /
                 ((hi-lo)*capacity))


def blend(base, learned, alpha, bound=.5):
    """alpha=0 preserves teacher exactly; alpha=1 uses clipped learned slope."""
    if not np.isfinite([base, learned, alpha, bound]).all() or alpha < 0 or bound <= 0:
        raise ValueError("Invalid calibration")
    if alpha == 0:
        return float(base)
    return float(np.clip(base + alpha*(learned-base), -bound, bound))


def inventory_adjusted_cash(result, initial_soc, capacity, common_salvage):
    """Common ex-post inventory correction; not the controller's terminal reward."""
    return float(result["native_cash_eur"] + common_salvage*capacity*
                 (result["native_final_soc"]-initial_soc))
