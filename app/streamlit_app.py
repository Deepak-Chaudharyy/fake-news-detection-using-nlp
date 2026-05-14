"""Streamlit demo: paste a news article, get a real/fake prediction.

Run with:
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# Make `src` importable when running via `streamlit run`
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from src.utils import load_config  # noqa: E402

LABELS = {0: "fake", 1: "real"}


@st.cache_resource(show_spinner=True)
def load_baseline(path: str):
    import joblib

    return joblib.load(path)


@st.cache_resource(show_spinner=True)
def load_transformer(path: str):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path)
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    return tok, model, device


def predict_baseline(pipe, text: str):
    pred = int(pipe.predict([text])[0])
    if hasattr(pipe.named_steps["clf"], "predict_proba"):
        proba = pipe.predict_proba([text])[0]
        return LABELS[pred], float(proba[pred]), {LABELS[i]: float(p) for i, p in enumerate(proba)}
    import numpy as np

    score = float(pipe.decision_function([text])[0])
    conf = 1.0 / (1.0 + np.exp(-abs(score)))
    return LABELS[pred], float(conf), {LABELS[pred]: float(conf), LABELS[1 - pred]: 1 - float(conf)}


def predict_transformer(tok, model, device, text: str):
    import torch

    enc = tok(text, truncation=True, max_length=256, return_tensors="pt").to(device)
    with torch.no_grad():
        logits = model(**enc).logits[0]
        probs = torch.softmax(logits, dim=-1)
    pred = int(torch.argmax(probs).item())
    return LABELS[pred], float(probs[pred].item()), {LABELS[i]: float(p) for i, p in enumerate(probs)}


def main() -> None:
    st.set_page_config(page_title="Fake News Detection", page_icon=None, layout="centered")
    st.title("Fake News Detection")
    st.caption("NLP demo: classical TF-IDF baseline vs. fine-tuned DistilBERT.")

    cfg = load_config()
    baseline_path = Path(cfg["baseline"]["output_dir"]) / "best.joblib"
    transformer_path = Path(cfg["transformer"]["output_dir"]) / "final"

    available = []
    if baseline_path.exists():
        available.append("Baseline (TF-IDF)")
    if transformer_path.exists():
        available.append("DistilBERT")

    if not available:
        st.error(
            "No trained models found. Run training first:\n"
            "```\npython -m src.train_baseline\npython -m src.train_transformer\n```"
        )
        return

    model_choice = st.sidebar.radio("Model", available, index=len(available) - 1)
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Repo:** local checkout")
    st.sidebar.markdown("**Hardware:** uses GPU if available, else CPU")

    text = st.text_area(
        "Paste a news article (title + body works best):",
        height=260,
        placeholder="Breaking: ...",
    )

    if st.button("Classify", type="primary", use_container_width=True):
        if not text.strip():
            st.warning("Please paste some text.")
            return

        with st.spinner("Running model..."):
            if model_choice.startswith("Baseline"):
                pipe = load_baseline(str(baseline_path))
                label, conf, dist = predict_baseline(pipe, text)
            else:
                tok, model, device = load_transformer(str(transformer_path))
                label, conf, dist = predict_transformer(tok, model, device, text)

        col1, col2 = st.columns(2)
        col1.metric("Prediction", label.upper())
        col2.metric("Confidence", f"{conf*100:.1f}%")
        st.progress(conf)
        st.markdown("**Class probabilities**")
        st.bar_chart(dist)


if __name__ == "__main__":
    main()
