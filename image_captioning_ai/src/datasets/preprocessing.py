"""Unified dataset validation, cleaning, statistics, and split logic.

Every loader in this package (`coco_loader`, `flickr_loader`,
`visual_genome_loader`, `web_caption_loader`) produces a pandas DataFrame with
the shared schema:

    image_path, image_id, caption, dataset_name

This module operates only on that unified schema so downstream code never
needs to know which raw dataset a row came from.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
from PIL import Image, UnidentifiedImageError

UNIFIED_COLUMNS = ["image_path", "image_id", "caption", "dataset_name"]

_WORD_LEVEL_ALLOWED = re.compile(r"[^a-z0-9\s']")
_WHITESPACE = re.compile(r"\s+")


def clean_caption(text: str, mode: str = "word_level") -> str:
    """Clean a raw caption string.

    mode="word_level": lowercase, strip punctuation except apostrophes, collapse
        whitespace. Used for LSTM/attention models with a manual vocabulary.
    mode="transformer": light cleanup only (trim whitespace, fix stray spacing
        around punctuation) so subword tokenizers keep useful punctuation.
    """
    text = text.strip().replace("\n", " ")
    if mode == "word_level":
        text = text.lower()
        text = text.replace("-", " ")
        text = _WORD_LEVEL_ALLOWED.sub(" ", text)
        text = _WHITESPACE.sub(" ", text).strip()
    else:
        text = _WHITESPACE.sub(" ", text).strip()
        text = re.sub(r"\s+([.,!?])", r"\1", text)
    return text


def _hash_image(path: Path) -> Optional[str]:
    try:
        with Image.open(path) as img:
            img.verify()
        return hashlib.md5(path.read_bytes()).hexdigest()
    except (FileNotFoundError, UnidentifiedImageError, OSError):
        return None


def validate_dataset(df: pd.DataFrame, check_images: bool = True) -> Dict[str, pd.DataFrame]:
    """Split a unified-schema DataFrame into (clean, rejected) and report why.

    Checks: missing image files, corrupted/unreadable images, empty captions,
    and exact duplicate (image_id, caption) pairs.
    Returns {"clean": df, "rejected": df_with_reason_column}.
    """
    for col in UNIFIED_COLUMNS:
        if col not in df.columns:
            raise ValueError(f"Dataset missing required column '{col}'")

    df = df.copy()
    reasons = pd.Series([None] * len(df), index=df.index, dtype=object)

    empty_mask = df["caption"].isna() | (df["caption"].astype(str).str.strip() == "")
    reasons[empty_mask] = "empty_caption"

    dup_mask = df.duplicated(subset=["image_id", "caption"], keep="first") & reasons.isna()
    reasons[dup_mask] = "duplicate_caption"

    if check_images:
        unique_paths = df.loc[reasons.isna(), "image_path"].unique()
        bad_paths = set()
        for p in unique_paths:
            path = Path(p)
            if not path.exists():
                bad_paths.add(p)
                continue
            if _hash_image(path) is None:
                bad_paths.add(p)
        missing_mask = df["image_path"].isin(bad_paths) & reasons.isna()
        reasons[missing_mask] = "missing_or_corrupted_image"

    rejected = df[reasons.notna()].assign(reject_reason=reasons[reasons.notna()])
    clean = df[reasons.isna()].reset_index(drop=True)
    return {"clean": clean, "rejected": rejected.reset_index(drop=True)}


def compute_statistics(df: pd.DataFrame, mode: str = "word_level") -> Dict[str, float]:
    """Compute dataset-level statistics used for reporting and vocabulary sizing."""
    lengths = df["caption"].astype(str).apply(lambda c: len(clean_caption(c, mode).split()))
    vocab = set()
    for cap in df["caption"].astype(str):
        vocab.update(clean_caption(cap, mode).split())

    return {
        "num_images": int(df["image_id"].nunique()),
        "num_captions": int(len(df)),
        "avg_captions_per_image": float(len(df) / max(df["image_id"].nunique(), 1)),
        "avg_caption_length": float(lengths.mean()) if len(lengths) else 0.0,
        "max_caption_length": int(lengths.max()) if len(lengths) else 0,
        "min_caption_length": int(lengths.min()) if len(lengths) else 0,
        "vocab_size": len(vocab),
        "datasets_included": sorted(df["dataset_name"].unique().tolist()),
    }


def create_splits(
    df: pd.DataFrame,
    train_split: float = 0.8,
    val_split: float = 0.1,
    test_split: float = 0.1,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign train/val/test splits at the image level (never leak an image's
    captions across splits) and return `df` with an added `split` column.
    """
    assert abs(train_split + val_split + test_split - 1.0) < 1e-6, "splits must sum to 1.0"

    image_ids = df["image_id"].drop_duplicates().sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n = len(image_ids)
    n_train = int(n * train_split)
    n_val = int(n * val_split)

    split_map = {}
    split_map.update({iid: "train" for iid in image_ids[:n_train]})
    split_map.update({iid: "val" for iid in image_ids[n_train : n_train + n_val]})
    split_map.update({iid: "test" for iid in image_ids[n_train + n_val :]})

    df = df.copy()
    df["split"] = df["image_id"].map(split_map)
    return df


def save_unified_csv(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
