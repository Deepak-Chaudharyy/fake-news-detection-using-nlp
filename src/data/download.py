"""Download the Kaggle fake-news dataset via kagglehub.

Usage:
    python -m src.data.download
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

from src.utils import ensure_dir, load_config


def download(cfg: dict) -> Path:
    import kagglehub

    slug = cfg["dataset"]["kaggle_slug"]
    raw_dir = ensure_dir(cfg["dataset"]["raw_dir"])

    print(f"[download] Pulling {slug} via kagglehub...")
    src_path = Path(kagglehub.dataset_download(slug))
    print(f"[download] kagglehub cache: {src_path}")

    # Mirror cache contents into the project's data/raw for portability.
    for item in src_path.rglob("*"):
        if item.is_file():
            rel = item.relative_to(src_path)
            target = raw_dir / rel
            ensure_dir(target.parent)
            if not target.exists():
                shutil.copy2(item, target)
    print(f"[download] Copied dataset to {raw_dir.resolve()}")
    return raw_dir


if __name__ == "__main__":
    cfg = load_config()
    try:
        download(cfg)
    except Exception as e:  # noqa: BLE001
        print(f"[download] FAILED: {e}", file=sys.stderr)
        print(
            "\nIf this is an auth error, set up Kaggle credentials:\n"
            "  1. Create an API token at https://www.kaggle.com/settings\n"
            "  2. Place kaggle.json at ~/.kaggle/kaggle.json (chmod 600)\n"
            "  3. Re-run: python -m src.data.download",
            file=sys.stderr,
        )
        sys.exit(1)
