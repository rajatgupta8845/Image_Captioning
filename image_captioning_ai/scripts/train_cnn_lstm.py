"""Convenience wrapper: train the CNN-LSTM baseline.

    python scripts/train_cnn_lstm.py
    python scripts/train_cnn_lstm.py --config configs/cnn_lstm.yaml --override dataset.name=flickr8k
"""
from __future__ import annotations

import argparse

from src.training.train import main

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/cnn_lstm.yaml")
    parser.add_argument("--override", action="append", default=[])
    args = parser.parse_args()
    main(args.config, args.override)
