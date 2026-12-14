"""Figures for Experiment 5, built from results.json. No repo source modified."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
CLASSES = ["LONG", "NEUTRAL", "SHORT"]


def main():
    R = json.loads((HERE / "results.json").read_text())
    ev = R["C_evaluation"]

    # 1) confusion matrix
    cm = np.array(ev["confusion_matrix_rows_true_LONG_NEU_SHORT"], float)
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(3)); ax.set_xticklabels(CLASSES); ax.set_yticks(range(3)); ax.set_yticklabels(CLASSES)
    ax.set_xlabel("predicted"); ax.set_ylabel("true (SI regime)")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cmn[i,j]:.2f}\n({int(cm[i,j])})", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.5 else "black", fontsize=9)
    ax.set_title(f"Regime confusion (test)  acc={ev['accuracy']:.3f}")
    fig.colorbar(im, ax=ax, fraction=0.046); fig.tight_layout()
    fig.savefig(HERE / "confusion_matrix.png", dpi=140); plt.close(fig)

    # 2) reliability curves
    fig, ax = plt.subplots(figsize=(5.0, 4.6))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
    for name in CLASSES:
        rel = np.array(R["C_evaluation"]["calibration"][name]["reliability"], float)
        if len(rel):
            ax.plot(rel[:, 0], rel[:, 1], "o-", label=f"{name} (ECE={R['C_evaluation']['calibration'][name]['ece']:.3f})")
    ax.set_xlabel("predicted probability"); ax.set_ylabel("observed frequency")
    ax.set_title("Calibration (isotonic, Aug-Sep)"); ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(HERE / "reliability.png", dpi=140); plt.close(fig)

    # 3) factorial comparison bars (both cadences, F1 & F2)
    econ = R["B4_economics"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharey=False)
    order = ["I0_DAM", "I2_point", "I2_regEV", "I2_regCVaR", "I3_perfect"]
    nice = {"I0_DAM": "I0 DAM\n(floor)", "I2_point": "I2 point", "I2_regEV": "I2 reg-EV",
            "I2_regCVaR": "I2 reg-CVaR", "I3_perfect": "I3 perfect\n(ceiling)"}
    colors = {"I0_DAM": "#888", "I2_point": "#4C72B0", "I2_regEV": "#55A868",
              "I2_regCVaR": "#C44E52", "I3_perfect": "#CCB974"}
    for i, cad in enumerate(("coarse", "fine")):
        for j, flex in enumerate(("F1", "F2")):
            ax = axes[i, j]
            rows = {r["row"]: r for r in econ[cad]["rows"] if r["flex"] == flex}
            vals = [rows[o]["eur_day_above_corner"] for o in order]
            floor = econ[cad][f"floor_{flex}"]
            ax.bar(range(len(order)), vals, color=[colors[o] for o in order])
            ax.axhline(floor, color="red", ls="--", lw=1, label=f"DAM floor {floor:+.1f}")
            ax.set_xticks(range(len(order))); ax.set_xticklabels([nice[o] for o in order], fontsize=8)
            ax.set_title(f"{cad} cadence · {flex}"); ax.set_ylabel("EUR/day above corner")
            ax.legend(fontsize=8); ax.grid(alpha=.3, axis="y")
            for k, v in enumerate(vals):
                ax.text(k, v, f"{v:+.0f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
    fig.suptitle("Experiment 5: regime-aware vs point-forecast I2 (above I0xF0 corner 356.15 EUR/day)")
    fig.tight_layout(); fig.savefig(HERE / "factorial_comparison.png", dpi=140); plt.close(fig)
    print("saved confusion_matrix.png, reliability.png, factorial_comparison.png")


if __name__ == "__main__":
    main()
