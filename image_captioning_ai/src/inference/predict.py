"""Single-image and batch inference: load a trained checkpoint and generate
captions, saving predictions to JSON or CSV.

    # single image
    python -m src.inference.predict --config configs/vit_gpt2.yaml \
        --checkpoint checkpoints/vit_gpt2/best.pt --image path/to/image.jpg

    # batch
    python -m src.inference.predict --config configs/vit_gpt2.yaml \
        --checkpoint checkpoints/vit_gpt2/best.pt --image_dir path/to/images/ \
        --output predictions.json --decoding beam --beam_size 5

This module is also the one API/`app` code imports from, so the model-load
path is only implemented once (`load_model_for_inference`).
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import List, Optional, Tuple

import torch
from PIL import Image

from src.embeddings.vocab import END_IDX, START_IDX, Vocabulary
from src.inference.beam_search import beam_search_hf, beam_search_lstm, beam_search_transformer_scratch
from src.inference.sampling import greedy_decode_lstm, sample_decode_hf, sample_decode_lstm
from src.models import HUGGINGFACE_MODELS, WORD_LEVEL_MODELS, build_model
from src.training.checkpointing import load_checkpoint
from src.training.train import build_transforms
from src.utils.common import get_device
from src.utils.config import load_config

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_model_for_inference(config_path: str, checkpoint_path: str, device: Optional[torch.device] = None):
    config = load_config(config_path)
    device = device or get_device()
    is_word_level = config.model.name in WORD_LEVEL_MODELS

    vocab, tokenizer = None, None
    if is_word_level:
        vocab = Vocabulary.load(f"{config.checkpoint.dir}/vocab.json")
    else:
        from src.embeddings.tokenizer_utils import get_tokenizer

        tokenizer = get_tokenizer(config.dataset.tokenizer)

    model = build_model(config, vocab_size=len(vocab) if vocab else None, tokenizer=tokenizer)
    load_checkpoint(checkpoint_path, model, map_location=str(device))
    model = model.to(device)
    model.eval()

    _, transform = build_transforms(config)
    return model, config, vocab, tokenizer, transform, device


@torch.no_grad()
def predict_image(
    model, config, image_path: str, transform, vocab=None, tokenizer=None, device="cpu",
    decoding: str = "beam", beam_size: int = 5, max_len: Optional[int] = None,
) -> Tuple[str, Optional[float], float]:
    """Returns (caption, confidence, inference_time_seconds).
    `confidence` is the (length-normalized) log-probability of the chosen
    hypothesis where available (beam search); None for HF greedy/argmax paths
    that don't expose a comparable per-sequence score."""
    name = config.model.name
    max_len = max_len or config.dataset.max_caption_length

    pil_image = Image.open(image_path).convert("RGB")
    image_tensor = transform(pil_image).unsqueeze(0).to(device)

    start = time.perf_counter()
    confidence = None

    if name in WORD_LEVEL_MODELS:
        if name == "transformer_captioner":
            if decoding == "beam":
                beams = beam_search_transformer_scratch(model, image_tensor, beam_size, max_len)
                caption = vocab.decode(beams[0]["token_ids"])
                confidence = beams[0]["score"] / len(beams[0]["token_ids"])
            else:
                generated = model.generate_greedy(image_tensor, START_IDX, END_IDX, max_len)
                caption = vocab.decode(generated[0].tolist())
        elif decoding == "beam":
            beams = beam_search_lstm(model, image_tensor, beam_size, max_len)
            caption = vocab.decode(beams[0]["token_ids"])
            confidence = beams[0]["score"] / len(beams[0]["token_ids"])
        elif decoding == "greedy":
            results = greedy_decode_lstm(model, image_tensor, max_len)
            caption = vocab.decode(results[0]["token_ids"])
        else:  # top_k / nucleus
            top_k = config.evaluation.get("top_k", 50) if decoding == "top_k" else None
            top_p = config.evaluation.get("top_p", 0.9) if decoding == "nucleus" else None
            results = sample_decode_lstm(model, image_tensor, max_len, top_k=top_k, top_p=top_p)
            caption = vocab.decode(results[0]["token_ids"])
            confidence = (results[0]["log_prob_sum"] / max(len(results[0]["token_ids"]), 1)).item()
    else:
        if decoding == "beam":
            generated = beam_search_hf(model, image_tensor, num_beams=beam_size, max_length=max_len)
        elif decoding == "top_k":
            generated = sample_decode_hf(model, image_tensor, max_len, do_sample=True, top_k=config.evaluation.get("top_k", 50), top_p=1.0)
        elif decoding == "nucleus":
            generated = sample_decode_hf(model, image_tensor, max_len, do_sample=True, top_k=0, top_p=config.evaluation.get("top_p", 0.9))
        else:
            generated = model.generate(image_tensor, max_length=max_len, num_beams=1, do_sample=False)
        caption = tokenizer.decode(generated[0], skip_special_tokens=True).strip()

    inference_time = time.perf_counter() - start
    return caption, confidence, inference_time


def predict_batch(model, config, image_paths: List[str], transform, vocab=None, tokenizer=None, device="cpu", decoding: str = "beam", beam_size: int = 5) -> List[dict]:
    predictions = []
    for image_path in image_paths:
        caption, confidence, inference_time = predict_image(
            model, config, image_path, transform, vocab, tokenizer, device, decoding, beam_size
        )
        predictions.append(
            {
                "image_path": image_path,
                "caption": caption,
                "confidence": confidence,
                "inference_time_seconds": inference_time,
                "model_name": config.model.name,
                "decoding": decoding,
            }
        )
    return predictions


def save_predictions(predictions: List[dict], output_path: str) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".csv":
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(predictions[0].keys()))
            writer.writeheader()
            writer.writerows(predictions)
    else:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(predictions, f, indent=2, ensure_ascii=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference with a trained captioning model.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", help="Path to a single image")
    parser.add_argument("--image_dir", help="Directory of images for batch inference")
    parser.add_argument("--output", default="predictions.json", help="Output path (.json or .csv)")
    parser.add_argument("--decoding", default="beam", choices=["beam", "greedy", "top_k", "nucleus"])
    parser.add_argument("--beam_size", type=int, default=5)
    args = parser.parse_args()

    model, config, vocab, tokenizer, transform, device = load_model_for_inference(args.config, args.checkpoint)

    if args.image:
        caption, confidence, inference_time = predict_image(
            model, config, args.image, transform, vocab, tokenizer, device, args.decoding, args.beam_size
        )
        print(json.dumps({"caption": caption, "confidence": confidence, "inference_time_seconds": inference_time}, indent=2))
    elif args.image_dir:
        image_paths = [str(p) for p in Path(args.image_dir).iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS]
        predictions = predict_batch(model, config, image_paths, transform, vocab, tokenizer, device, args.decoding, args.beam_size)
        save_predictions(predictions, args.output)
        print(f"Wrote {len(predictions)} predictions to {args.output}")
    else:
        parser.error("Provide either --image or --image_dir")


if __name__ == "__main__":
    main()
