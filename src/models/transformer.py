"""DistilBERT classifier wrapper. Kept thin so train/eval scripts own the loop config."""
from __future__ import annotations

from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)


def load_tokenizer(model_name: str) -> PreTrainedTokenizerBase:
    return AutoTokenizer.from_pretrained(model_name)


def load_model(model_name: str, num_labels: int = 2) -> PreTrainedModel:
    return AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        id2label={0: "fake", 1: "real"},
        label2id={"fake": 0, "real": 1},
    )
