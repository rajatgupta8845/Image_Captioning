"""Convenience wrapper: fine-tune BLIP (or BLIP-2 via --config configs/blip2.yaml).

    python scripts/fine_tune_blip.py
    python scripts/fine_tune_blip.py --config configs/blip2.yaml
"""
from __future__ import annotations

import argparse

from src.training.train import main

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/blip.yaml")
    parser.add_argument("--override", action="append", default=[])
    args = parser.parse_args()
    main(args.config, args.override)
