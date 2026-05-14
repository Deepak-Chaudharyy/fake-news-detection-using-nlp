"""Train classical TF-IDF baselines and write metrics + model artifacts.

Usage:
    python -m src.train_baseline
"""
from __future__ import annotations

import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.models.baseline import build
from src.utils import ensure_dir, load_config, save_json, set_seed


def evaluate(model, X, y, split_name: str) -> dict:
    pred = model.predict(X)
    return {
        "split": split_name,
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred)),
        "recall": float(recall_score(y, pred)),
        "f1": float(f1_score(y, pred)),
        "confusion_matrix": confusion_matrix(y, pred).tolist(),
        "classification_report": classification_report(y, pred, output_dict=True),
    }


def main() -> None:
    cfg = load_config()
    set_seed(cfg["split"]["random_state"])

    proc = Path(cfg["dataset"]["processed_dir"])
    train = pd.read_csv(proc / "train.csv")
    val = pd.read_csv(proc / "val.csv")
    test = pd.read_csv(proc / "test.csv")

    X_train, y_train = train["text_baseline"].fillna(""), train["label"]
    X_val, y_val = val["text_baseline"].fillna(""), val["label"]
    X_test, y_test = test["text_baseline"].fillna(""), test["label"]

    out_models = ensure_dir(cfg["baseline"]["output_dir"])
    out_metrics = ensure_dir(cfg["reports"]["metrics_dir"])

    all_metrics: dict = {"models": {}}
    best_name, best_f1 = None, -1.0

    for name in cfg["baseline"]["models"]:
        print(f"\n=== Training {name} ===")
        t0 = time.time()
        pipe = build(name, cfg["baseline"]["vectorizer"])
        pipe.fit(X_train, y_train)
        train_secs = time.time() - t0
        print(f"[{name}] trained in {train_secs:.1f}s")

        val_m = evaluate(pipe, X_val, y_val, "val")
        test_m = evaluate(pipe, X_test, y_test, "test")
        print(f"[{name}] val   acc={val_m['accuracy']:.4f}  f1={val_m['f1']:.4f}")
        print(f"[{name}] test  acc={test_m['accuracy']:.4f}  f1={test_m['f1']:.4f}")

        model_path = out_models / f"{name}.joblib"
        joblib.dump(pipe, model_path)

        all_metrics["models"][name] = {
            "train_time_seconds": train_secs,
            "model_path": str(model_path),
            "val": val_m,
            "test": test_m,
        }
        if test_m["f1"] > best_f1:
            best_f1 = test_m["f1"]
            best_name = name

    all_metrics["best_model"] = {"name": best_name, "test_f1": best_f1}
    save_json(all_metrics, out_metrics / "baseline_metrics.json")

    # Also drop a symlink/copy for the best baseline
    if best_name:
        best_src = out_models / f"{best_name}.joblib"
        best_dst = out_models / "best.joblib"
        if best_dst.exists() or best_dst.is_symlink():
            best_dst.unlink()
        joblib.dump(joblib.load(best_src), best_dst)
        print(f"\nBest baseline: {best_name} (test F1={best_f1:.4f}) -> {best_dst}")

    print(f"Metrics written to {out_metrics / 'baseline_metrics.json'}")


if __name__ == "__main__":
    main()
