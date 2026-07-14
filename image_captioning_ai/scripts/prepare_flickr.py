"""Stage 1 (dataset preparation) for Flickr8k / Flickr30k.

    python scripts/prepare_flickr.py --dataset flickr8k --root data/raw/flickr8k \
        --output data/processed/flickr8k_captions.csv

Flickr8k is intended only for fast pipeline verification / small-scale
debugging runs; Flickr30k is used for intermediate-scale training and
cross-model comparison (see README). Both share the same preparation logic.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.datasets.flickr_loader import load_flickr8k, load_flickr30k
from src.datasets.preprocessing import compute_statistics, create_splits, save_unified_csv, validate_dataset

_LOADERS = {"flickr8k": load_flickr8k, "flickr30k": load_flickr30k}


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Flickr8k/Flickr30k into the unified caption schema.")
    parser.add_argument("--dataset", choices=list(_LOADERS.keys()), required=True)
    parser.add_argument("--root", required=True, help="Dataset root directory")
    parser.add_argument("--output", required=True)
    parser.add_argument("--train_split", type=float, default=0.8)
    parser.add_argument("--val_split", type=float, default=0.1)
    parser.add_argument("--test_split", type=float, default=0.1)
    parser.add_argument("--skip_image_check", action="store_true")
    args = parser.parse_args()

    print(f"[prepare_flickr] loading {args.dataset} from {args.root}")
    df = _LOADERS[args.dataset](args.root)
    print(f"[prepare_flickr] {len(df)} raw (image, caption) pairs")

    validated = validate_dataset(df, check_images=not args.skip_image_check)
    clean, rejected = validated["clean"], validated["rejected"]
    print(f"[prepare_flickr] {len(clean)} valid pairs, {len(rejected)} rejected")
    if len(rejected):
        print(rejected["reject_reason"].value_counts().to_string())

    split_df = create_splits(clean, args.train_split, args.val_split, args.test_split)
    save_unified_csv(split_df, args.output)

    stats = compute_statistics(split_df)
    stats["split_counts"] = split_df["split"].value_counts().to_dict()
    print("[prepare_flickr] dataset statistics:")
    print(json.dumps(stats, indent=2))

    stats_path = Path(args.output).with_suffix(".stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"[prepare_flickr] wrote {args.output} and {stats_path}")


if __name__ == "__main__":
    main()
