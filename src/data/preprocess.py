"""Clean text and produce train/val/test splits.

Reads Fake.csv + True.csv from the Kaggle archive and writes
train.csv / val.csv / test.csv to the processed_dir defined in config.

Usage:
    python -m src.data.preprocess
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils import ensure_dir, load_config, save_json

URL_RE = re.compile(r"https?://\S+|www\.\S+")
HTML_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")
PUNCT_RE = re.compile(r"[^\w\s]")


def clean_text(
    text: str,
    *,
    lowercase: bool,
    remove_urls: bool,
    remove_html: bool,
    remove_punct: bool,
) -> str:
    if not isinstance(text, str):
        return ""
    if remove_urls:
        text = URL_RE.sub(" ", text)
    if remove_html:
        text = HTML_RE.sub(" ", text)
    if lowercase:
        text = text.lower()
    if remove_punct:
        text = PUNCT_RE.sub(" ", text)
    text = WS_RE.sub(" ", text).strip()
    return text


def _resolve_csv(raw_dir: Path, configured: str) -> Path:
    """Find the CSV even if the archive structure differs slightly."""
    candidate = raw_dir / configured
    if candidate.exists():
        return candidate
    name = Path(configured).name
    matches = list(raw_dir.rglob(name))
    if not matches:
        raise FileNotFoundError(
            f"Could not find {name} under {raw_dir}. "
            f"Run `python -m src.data.download` first."
        )
    return matches[0]


def load_raw(cfg: dict) -> pd.DataFrame:
    raw_dir = Path(cfg["dataset"]["raw_dir"])
    fake_path = _resolve_csv(raw_dir, cfg["dataset"]["fake_csv"])
    true_path = _resolve_csv(raw_dir, cfg["dataset"]["true_csv"])
    print(f"[preprocess] Reading {fake_path}")
    print(f"[preprocess] Reading {true_path}")
    fake = pd.read_csv(fake_path)
    true = pd.read_csv(true_path)
    fake["label"] = cfg["label_map"]["fake"]
    true["label"] = cfg["label_map"]["real"]
    df = pd.concat([fake, true], ignore_index=True)
    return df


def build_text_columns(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    pp = cfg["preprocess"]
    title_col = "title" if "title" in df.columns else None
    body_col = "text" if "text" in df.columns else None
    if body_col is None:
        raise ValueError(f"Expected a 'text' column. Got: {df.columns.tolist()}")

    base = df[body_col].fillna("")
    if pp["use_title"] and title_col is not None:
        base = df[title_col].fillna("") + ". " + base

    # Two variants: one for classical baseline (aggressive cleaning),
    # one for transformer (keeps punctuation/casing-friendly).
    df["text_baseline"] = base.apply(
        lambda t: clean_text(
            t,
            lowercase=pp["lowercase"],
            remove_urls=pp["remove_urls"],
            remove_html=pp["remove_html"],
            remove_punct=pp["remove_punct_for_baseline"],
        )
    )
    df["text_transformer"] = base.apply(
        lambda t: clean_text(
            t,
            lowercase=False,
            remove_urls=pp["remove_urls"],
            remove_html=pp["remove_html"],
            remove_punct=False,
        )
    )

    keep = df["text_transformer"].str.len() >= pp["min_chars"]
    dropped = (~keep).sum()
    if dropped:
        print(f"[preprocess] Dropping {dropped} short rows (< {pp['min_chars']} chars)")
    df = df[keep].reset_index(drop=True)
    return df[["text_baseline", "text_transformer", "label"]]


def split(df: pd.DataFrame, cfg: dict) -> dict[str, pd.DataFrame]:
    sp = cfg["split"]
    stratify = df["label"] if sp["stratify"] else None

    train_df, test_df = train_test_split(
        df,
        test_size=sp["test_size"],
        random_state=sp["random_state"],
        stratify=stratify,
    )
    # Carve val out of remaining train.
    val_relative = sp["val_size"] / (1.0 - sp["test_size"])
    stratify_t = train_df["label"] if sp["stratify"] else None
    train_df, val_df = train_test_split(
        train_df,
        test_size=val_relative,
        random_state=sp["random_state"],
        stratify=stratify_t,
    )
    return {
        "train": train_df.reset_index(drop=True),
        "val": val_df.reset_index(drop=True),
        "test": test_df.reset_index(drop=True),
    }


def main() -> None:
    cfg = load_config()
    out_dir = ensure_dir(cfg["dataset"]["processed_dir"])

    df = load_raw(cfg)
    print(f"[preprocess] Raw rows: {len(df):,}  label dist: {df['label'].value_counts().to_dict()}")

    df = build_text_columns(df, cfg)
    splits = split(df, cfg)

    summary = {}
    for name, part in splits.items():
        path = out_dir / f"{name}.csv"
        part.to_csv(path, index=False)
        summary[name] = {
            "rows": int(len(part)),
            "label_dist": {int(k): int(v) for k, v in part["label"].value_counts().items()},
            "path": str(path),
        }
        print(f"[preprocess] Wrote {path} ({len(part):,} rows)")

    save_json(summary, Path(cfg["reports"]["metrics_dir"]) / "data_split_summary.json")
    print("[preprocess] Done.")


if __name__ == "__main__":
    main()
