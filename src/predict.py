"""CLI to classify a news snippet as real or fake.

Examples:
    python -m src.predict --text "Breaking: scientists discover ..."
    python -m src.predict --text "..." --model baseline
    python -m src.predict --file article.txt --model transformer
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.utils import load_config

LABELS = {0: "fake", 1: "real"}


def predict_baseline(text: str, model_path: Path) -> tuple[str, float]:
    import joblib

    pipe = joblib.load(model_path)
    pred = int(pipe.predict([text])[0])
    if hasattr(pipe.named_steps["clf"], "predict_proba"):
        proba = pipe.predict_proba([text])[0]
        conf = float(proba[pred])
    else:
        # LinearSVC: convert decision function to a [0,1] confidence proxy
        import numpy as np

        score = float(pipe.decision_function([text])[0])
        conf = float(1.0 / (1.0 + np.exp(-abs(score))))
    return LABELS[pred], conf


def predict_transformer(text: str, model_dir: Path) -> tuple[str, float]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    enc = tokenizer(text, truncation=True, max_length=256, return_tensors="pt").to(device)
    with torch.no_grad():
        logits = model(**enc).logits[0]
        probs = torch.softmax(logits, dim=-1)
        pred = int(torch.argmax(probs).item())
        conf = float(probs[pred].item())
    return LABELS[pred], conf


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify text as real or fake news.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--text", type=str, help="Inline text to classify.")
    src.add_argument("--file", type=Path, help="Path to a text file to classify.")
    parser.add_argument(
        "--model",
        choices=["baseline", "transformer"],
        default="transformer",
        help="Which trained model to use.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Override the default model location.",
    )
    args = parser.parse_args()

    text = args.text if args.text else args.file.read_text()
    cfg = load_config()

    if args.model == "baseline":
        path = args.model_path or Path(cfg["baseline"]["output_dir"]) / "best.joblib"
        if not path.exists():
            sys.exit(f"Baseline model not found at {path}. Run train_baseline first.")
        label, conf = predict_baseline(text, path)
    else:
        path = args.model_path or Path(cfg["transformer"]["output_dir"]) / "final"
        if not path.exists():
            sys.exit(f"Transformer model not found at {path}. Run train_transformer first.")
        label, conf = predict_transformer(text, path)

    print(f"prediction: {label}")
    print(f"confidence: {conf:.4f}")


if __name__ == "__main__":
    main()
