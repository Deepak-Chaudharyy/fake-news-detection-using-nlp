"""Fine-tune DistilBERT on the fake-news dataset.

Tuned for a 4 GB GPU (GTX 1650): fp16 + small batch + grad accumulation.
Falls back to CPU if no CUDA device is available (slow, intended for debugging).

Usage:
    python -m src.train_transformer
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from transformers import (
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from src.models.transformer import load_model, load_tokenizer
from src.utils import ensure_dir, load_config, save_json, set_seed


def to_hf_dataset(df: pd.DataFrame) -> Dataset:
    return Dataset.from_pandas(
        df[["text_transformer", "label"]].rename(columns={"text_transformer": "text"}),
        preserve_index=False,
    )


def compute_metrics(eval_pred) -> dict:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds),
        "precision": precision_score(labels, preds),
        "recall": recall_score(labels, preds),
    }


def evaluate_split(trainer: Trainer, ds: Dataset, name: str) -> dict:
    out = trainer.predict(ds)
    preds = np.argmax(out.predictions, axis=-1)
    labels = out.label_ids
    return {
        "split": name,
        "accuracy": float(accuracy_score(labels, preds)),
        "precision": float(precision_score(labels, preds)),
        "recall": float(recall_score(labels, preds)),
        "f1": float(f1_score(labels, preds)),
        "confusion_matrix": confusion_matrix(labels, preds).tolist(),
        "classification_report": classification_report(labels, preds, output_dict=True),
    }


def main() -> None:
    cfg = load_config()
    tcfg = cfg["transformer"]
    set_seed(tcfg["seed"])

    proc = Path(cfg["dataset"]["processed_dir"])
    train_df = pd.read_csv(proc / "train.csv")
    val_df = pd.read_csv(proc / "val.csv")
    test_df = pd.read_csv(proc / "test.csv")

    print(f"[transformer] sizes train={len(train_df)} val={len(val_df)} test={len(test_df)}")
    cuda = torch.cuda.is_available()
    print(f"[transformer] CUDA available: {cuda}  device: "
          f"{torch.cuda.get_device_name(0) if cuda else 'cpu'}")
    use_fp16 = bool(tcfg["fp16"] and cuda)

    tokenizer = load_tokenizer(tcfg["model_name"])
    model = load_model(tcfg["model_name"])

    def tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=tcfg["max_length"],
        )

    train_ds = to_hf_dataset(train_df).map(tokenize, batched=True, remove_columns=["text"])
    val_ds = to_hf_dataset(val_df).map(tokenize, batched=True, remove_columns=["text"])
    test_ds = to_hf_dataset(test_df).map(tokenize, batched=True, remove_columns=["text"])

    out_dir = ensure_dir(tcfg["output_dir"])

    args = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=tcfg["epochs"],
        per_device_train_batch_size=tcfg["batch_size"],
        per_device_eval_batch_size=tcfg["batch_size"] * 2,
        gradient_accumulation_steps=tcfg["grad_accum_steps"],
        learning_rate=tcfg["learning_rate"],
        weight_decay=tcfg["weight_decay"],
        warmup_ratio=tcfg["warmup_ratio"],
        fp16=use_fp16,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        logging_steps=100,
        report_to="none",
        save_total_limit=1,
        dataloader_num_workers=2,
        seed=tcfg["seed"],
    )

    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        data_collator=collator,
        compute_metrics=compute_metrics,
    )

    t0 = time.time()
    trainer.train()
    train_secs = time.time() - t0
    print(f"[transformer] trained in {train_secs:.1f}s ({train_secs/60:.1f} min)")

    val_m = evaluate_split(trainer, val_ds, "val")
    test_m = evaluate_split(trainer, test_ds, "test")
    print(f"[transformer] val   acc={val_m['accuracy']:.4f}  f1={val_m['f1']:.4f}")
    print(f"[transformer] test  acc={test_m['accuracy']:.4f}  f1={test_m['f1']:.4f}")

    final_model_dir = out_dir / "final"
    trainer.save_model(str(final_model_dir))
    tokenizer.save_pretrained(str(final_model_dir))

    metrics = {
        "model_name": tcfg["model_name"],
        "train_time_seconds": train_secs,
        "device": torch.cuda.get_device_name(0) if cuda else "cpu",
        "fp16": use_fp16,
        "batch_size": tcfg["batch_size"],
        "grad_accum_steps": tcfg["grad_accum_steps"],
        "epochs": tcfg["epochs"],
        "max_length": tcfg["max_length"],
        "model_path": str(final_model_dir),
        "val": val_m,
        "test": test_m,
    }
    metrics_path = Path(cfg["reports"]["metrics_dir"]) / "transformer_metrics.json"
    save_json(metrics, metrics_path)
    print(f"[transformer] Metrics -> {metrics_path}")
    print(f"[transformer] Model   -> {final_model_dir}")


if __name__ == "__main__":
    main()
