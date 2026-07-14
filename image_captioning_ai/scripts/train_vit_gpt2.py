"""Convenience wrapper: fine-tune ViT-GPT2.

    python scripts/train_vit_gpt2.py
    python scripts/train_vit_gpt2.py --config configs/vit_gpt2.yaml --override training.batch_size=8
"""
from __future__ import annotations

import argparse

from src.training.train import main

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/vit_gpt2.yaml")
    parser.add_argument("--override", action="append", default=[])
    args = parser.parse_args()
    main(args.config, args.override)
