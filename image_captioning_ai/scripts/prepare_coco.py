"""Stage 1 (dataset preparation) for MS COCO Captions.

    python scripts/prepare_coco.py --root data/raw/coco --output data/processed/coco_captions.csv

Loads COCO's annotation JSONs, validates images/captions, assigns
train/val/test splits at the image level, prints dataset statistics, and
writes the unified (image_path, image_id, caption, dataset_name, split) CSV
that every downstream `CaptionDataset` reads from.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.datasets.coco_loader import load_coco_captions
from src.datasets.preprocessing import compute_statistics, create_splits, save_unified_csv, validate_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare MS COCO Captions into the unified caption schema.")
    parser.add_argument("--root", default="data/raw/coco", help="COCO root directory (contains annotations/, train2017/, val2017/)")
    parser.add_argument("--output", default="data/processed/coco_captions.csv")
    parser.add_argument("--train_split", type=float, default=0.8)
    parser.add_argument("--val_split", type=float, default=0.1)
    parser.add_argument("--test_split", type=float, default=0.1)
    parser.add_argument("--skip_image_check", action="store_true", help="Skip per-image existence/corruption checks (faster, less safe)")
    args = parser.parse_args()

    print(f"[prepare_coco] loading annotations from {args.root}")
    df = load_coco_captions(args.root)
    print(f"[prepare_coco] {len(df)} raw (image, caption) pairs")

    validated = validate_dataset(df, check_images=not args.skip_image_check)
    clean, rejected = validated["clean"], validated["rejected"]
    print(f"[prepare_coco] {len(clean)} valid pairs, {len(rejected)} rejected")
    if len(rejected):
        print(rejected["reject_reason"].value_counts().to_string())

    split_df = create_splits(clean, args.train_split, args.val_split, args.test_split)
    save_unified_csv(split_df, args.output)

    stats = compute_statistics(split_df)
    stats["split_counts"] = split_df["split"].value_counts().to_dict()
    print("[prepare_coco] dataset statistics:")
    print(json.dumps(stats, indent=2))

    stats_path = Path(args.output).with_suffix(".stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"[prepare_coco] wrote {args.output} and {stats_path}")


if __name__ == "__main__":
    main()
