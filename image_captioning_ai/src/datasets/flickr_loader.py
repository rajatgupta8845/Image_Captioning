"""Loaders for Flickr8k and Flickr30k -> unified caption schema.

Both datasets are distributed in slightly different formats depending on
source (official token files vs. the common Kaggle re-releases), so this
module auto-detects the caption-file format rather than assuming one layout.

Flickr8k is used only for fast pipeline verification and small-scale
debugging runs -- it is intentionally cheap to load end to end. Flickr30k is
used for intermediate-scale training and cross-model comparison.

Recognized layouts:
    1. Official token file: "<image>.jpg#<caption_idx>\t<caption>"
    2. Kaggle `captions.txt`: header "image,caption" (comma separated)
    3. Kaggle `results.csv` (Flickr30k): "image_name| comment_number| comment"
"""
from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

_IMAGE_DIR_CANDIDATES = ["Images", "images", "Flicker8k_Dataset", "flickr30k_images", "flickr30k-images"]
_CAPTION_FILE_CANDIDATES = [
    "captions.txt",
    "Flickr8k.token.txt",
    "results.csv",
    "results_20130124.token",
]


def _find_image_dir(root_dir: Path) -> Path:
    for name in _IMAGE_DIR_CANDIDATES:
        candidate = root_dir / name
        if candidate.is_dir():
            return candidate
    # Fall back to the root itself if images sit alongside the caption file.
    return root_dir


def _find_caption_file(root_dir: Path) -> Path:
    for name in _CAPTION_FILE_CANDIDATES:
        candidate = root_dir / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"No recognized caption file found under {root_dir}. Expected one of "
        f"{_CAPTION_FILE_CANDIDATES}."
    )


def _parse_caption_file(caption_file: Path) -> pd.DataFrame:
    with open(caption_file, "r", encoding="utf-8", errors="ignore") as f:
        first_line = f.readline().strip()

    rows = []
    if first_line.lower().startswith("image") and "," in first_line:
        # Kaggle captions.txt: "image,caption"
        with open(caption_file, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.reader(f)
            header = next(reader)
            for parts in reader:
                if len(parts) < 2:
                    continue
                image_name, caption = parts[0], ",".join(parts[1:])
                rows.append((image_name.strip(), caption.strip()))
    elif "|" in first_line:
        # Flickr30k results.csv: "image_name| comment_number| comment"
        with open(caption_file, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()
        start_idx = 1 if lines[0].lower().startswith("image_name") else 0
        for line in lines[start_idx:]:
            parts = line.strip().split("|")
            if len(parts) < 3:
                continue
            image_name, _, caption = parts[0], parts[1], "|".join(parts[2:])
            rows.append((image_name.strip(), caption.strip()))
    else:
        # Official token file: "image.jpg#0\tcaption"
        with open(caption_file, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line or "\t" not in line:
                    continue
                image_field, caption = line.split("\t", 1)
                image_name = image_field.split("#")[0]
                rows.append((image_name.strip(), caption.strip()))

    return pd.DataFrame(rows, columns=["image_name", "caption"])


def _load_flickr(root_dir: str | Path, dataset_name: str) -> pd.DataFrame:
    root_dir = Path(root_dir)
    image_dir = _find_image_dir(root_dir)
    caption_file = _find_caption_file(root_dir)
    parsed = _parse_caption_file(caption_file)

    parsed["image_path"] = parsed["image_name"].apply(lambda name: str(image_dir / name))
    parsed["image_id"] = parsed["image_name"].apply(lambda name: f"{dataset_name}_{Path(name).stem}")
    parsed["dataset_name"] = dataset_name

    return parsed[["image_path", "image_id", "caption", "dataset_name"]].reset_index(drop=True)


def load_flickr8k(root_dir: str | Path) -> pd.DataFrame:
    """Load Flickr8k for quick pipeline verification / small-scale experiments."""
    return _load_flickr(root_dir, dataset_name="flickr8k")


def load_flickr30k(root_dir: str | Path) -> pd.DataFrame:
    """Load Flickr30k for intermediate-scale training and model comparison."""
    return _load_flickr(root_dir, dataset_name="flickr30k")
