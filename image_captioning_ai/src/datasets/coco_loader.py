"""Loader for MS COCO Captions -> unified (image_path, image_id, caption, dataset_name) schema.

Expected layout (standard COCO release):

    root_dir/
        annotations/captions_train2017.json
        annotations/captions_val2017.json
        train2017/*.jpg
        val2017/*.jpg

MS COCO is the primary dataset for final supervised training and evaluation:
it provides ~5 human-written captions per image, which is what the BLEU /
METEOR / ROUGE-L / CIDEr / SPICE metrics expect as references.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import pandas as pd

DEFAULT_COCO_SPLITS = ("train2017", "val2017")


def load_coco_captions(root_dir: str | Path, image_splits: Iterable[str] = DEFAULT_COCO_SPLITS) -> pd.DataFrame:
    """Parse COCO annotation JSON files into the unified caption schema.

    `image_splits` refers to the *physical* COCO release folders
    (train2017/val2017), not the train/val/test split used for model
    selection -- that logical split is assigned later by
    `preprocessing.create_splits` so held-out test images are not implicitly
    determined by COCO's own train/val partition.
    """
    root_dir = Path(root_dir)
    rows = []

    for image_split in image_splits:
        ann_path = root_dir / "annotations" / f"captions_{image_split}.json"
        if not ann_path.exists():
            raise FileNotFoundError(
                f"COCO annotation file not found: {ann_path}. Download and extract "
                f"the COCO 2017 'train/val annotations' archive into {root_dir}."
            )
        with open(ann_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        image_id_to_file = {img["id"]: img["file_name"] for img in data["images"]}
        image_dir = root_dir / image_split

        for ann in data["annotations"]:
            image_id = ann["image_id"]
            file_name = image_id_to_file.get(image_id)
            if file_name is None:
                continue
            rows.append(
                {
                    "image_path": str(image_dir / file_name),
                    "image_id": f"coco_{image_id}",
                    "caption": ann["caption"],
                    "dataset_name": "coco",
                }
            )

    return pd.DataFrame(rows, columns=["image_path", "image_id", "caption", "dataset_name"])
