"""Generate evaluation plots from saved metrics JSON files.

Reads:
    reports/metrics/baseline_metrics.json
    reports/metrics/transformer_metrics.json

Writes confusion-matrix PNGs and a comparison bar chart to reports/figures/.

Usage:
    python -m src.evaluate
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.utils import ensure_dir, load_config, load_json


def plot_confusion(cm: list[list[int]], title: str, out_path: Path) -> None:
    arr = np.array(cm)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    sns.heatmap(
        arr,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["fake", "real"],
        yticklabels=["fake", "real"],
        cbar=False,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    metrics_dir = Path(cfg["reports"]["metrics_dir"])
    fig_dir = ensure_dir(cfg["reports"]["figures_dir"])

    rows: list[tuple[str, dict]] = []

    bp = metrics_dir / "baseline_metrics.json"
    if bp.exists():
        bm = load_json(bp)
        for name, m in bm["models"].items():
            plot_confusion(
                m["test"]["confusion_matrix"],
                f"{name} (test)",
                fig_dir / f"cm_{name}_test.png",
            )
            rows.append((name, m["test"]))

    tp = metrics_dir / "transformer_metrics.json"
    if tp.exists():
        tm = load_json(tp)
        plot_confusion(
            tm["test"]["confusion_matrix"],
            "DistilBERT (test)",
            fig_dir / "cm_distilbert_test.png",
        )
        rows.append(("distilbert", tm["test"]))

    if not rows:
        print("[evaluate] No metrics JSON found yet. Train models first.")
        return

    # Comparison bar chart
    names = [r[0] for r in rows]
    metrics = ["accuracy", "precision", "recall", "f1"]
    fig, ax = plt.subplots(figsize=(8, 5))
    width = 0.2
    x = np.arange(len(names))
    for i, m in enumerate(metrics):
        ax.bar(x + i * width, [r[1][m] for r in rows], width, label=m)
    ax.set_xticks(x + 1.5 * width)
    ax.set_xticklabels(names, rotation=15)
    ax.set_ylim(0.0, 1.02)
    ax.set_ylabel("Score (test split)")
    ax.set_title("Model comparison on test split")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    out = fig_dir / "model_comparison.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[evaluate] Wrote plots to {fig_dir}")


if __name__ == "__main__":
    main()
