"""Convenience wrapper around `src.inference.predict` (single-image or
batch-directory inference).

    python scripts/run_inference.py --config configs/cnn_lstm.yaml \
        --checkpoint checkpoints/cnn_lstm/best.pt --image sample.jpg

    python scripts/run_inference.py --config configs/blip.yaml \
        --checkpoint checkpoints/blip/best.pt --image_dir data/raw/coco/val2017 \
        --output predictions.csv --decoding beam --beam_size 5
"""
from __future__ import annotations

from src.inference.predict import main

if __name__ == "__main__":
    main()
