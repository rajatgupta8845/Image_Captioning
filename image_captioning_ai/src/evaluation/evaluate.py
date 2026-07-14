"""Full test-set evaluation: load a trained checkpoint, decode the held-out
test split with every decoding strategy listed in the config, and report the
full metric suite (BLEU-1..4, METEOR, ROUGE-L, CIDEr, SPICE) per strategy.

    python -m src.evaluation.evaluate --config configs/cnn_lstm.yaml \
        --checkpoint checkpoints/cnn_lstm/best.pt --output results/cnn_lstm_test.json

This is deliberately separate from `training/validate.py`'s per-epoch
validation: that module only greedy-decodes (for speed, every epoch), while
this script is meant to be run once after training finishes and exhaustively
compares beam sizes / sampling strategies on the test split.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional

import torch
from torch.utils.data import DataLoader

from src.datasets.caption_dataset import CaptionEvalDataset, eval_collate_fn
from src.embeddings.vocab import END_IDX, START_IDX, Vocabulary
from src.evaluation.metrics import compute_metrics
from src.inference.beam_search import beam_search_hf, beam_search_lstm, beam_search_transformer_scratch
from src.inference.sampling import greedy_decode_lstm
from src.models import HUGGINGFACE_MODELS, WORD_LEVEL_MODELS, build_model
from src.training.checkpointing import load_checkpoint
from src.training.train import build_transforms
from src.utils.common import get_device
from src.utils.config import load_config


@torch.no_grad()
def decode_split(model, config, loader, decoding: str, beam_size: int, vocab=None, tokenizer=None, device="cpu"):
    """Decode every image in `loader` with a single strategy ("greedy",
    "beam", "top_k", "nucleus"). Returns (references, hypotheses) dicts."""
    name = config.model.name
    max_len = config.dataset.max_caption_length
    references: Dict[str, list] = {}
    hypotheses: Dict[str, str] = {}

    for batch in loader:
        images = batch["image"].to(device)

        if name in WORD_LEVEL_MODELS:
            captions = _decode_word_level(model, images, name, decoding, beam_size, max_len, vocab, device)
        else:
            captions = _decode_huggingface(model, images, decoding, beam_size, max_len, tokenizer, config)

        for image_id, refs, hyp in zip(batch["image_id"], batch["references"], captions):
            references[image_id] = refs
            hypotheses[image_id] = hyp.strip()

    return references, hypotheses


def _decode_word_level(model, images, name, decoding, beam_size, max_len, vocab, device):
    if decoding == "beam":
        captions = []
        for i in range(images.size(0)):
            single = images[i : i + 1]
            if name == "transformer_captioner":
                results = beam_search_transformer_scratch(model, single, beam_size, max_len)
            else:
                results = beam_search_lstm(model, single, beam_size, max_len)
            captions.append(vocab.decode(results[0]["token_ids"]))
        return captions

    if decoding == "greedy" and name != "transformer_captioner":
        results = greedy_decode_lstm(model, images, max_len)
        return [vocab.decode(r["token_ids"]) for r in results]

    if name == "transformer_captioner":
        generated = model.generate_greedy(images, START_IDX, END_IDX, max_len)
        return [vocab.decode(ids.tolist()) for ids in generated]

    from src.inference.sampling import sample_decode_lstm

    results = sample_decode_lstm(model, images, max_len, top_k=50, top_p=0.9)
    return [vocab.decode(r["token_ids"]) for r in results]


def _decode_huggingface(model, images, decoding, beam_size, max_len, tokenizer, config):
    if decoding == "beam":
        generated = beam_search_hf(model, images, num_beams=beam_size, max_length=max_len)
    elif decoding == "top_k":
        from src.inference.sampling import sample_decode_hf

        generated = sample_decode_hf(model, images, max_len, do_sample=True, top_k=config.evaluation.get("top_k", 50), top_p=1.0)
    elif decoding == "nucleus":
        from src.inference.sampling import sample_decode_hf

        generated = sample_decode_hf(model, images, max_len, do_sample=True, top_k=0, top_p=config.evaluation.get("top_p", 0.9))
    else:  # greedy
        generated = model.generate(images, max_length=max_len, num_beams=1, do_sample=False)
    return tokenizer.batch_decode(generated, skip_special_tokens=True)


def main(config_path: str, checkpoint_path: str, output_path: str, batch_size: Optional[int] = None) -> None:
    config = load_config(config_path)
    device = get_device()
    is_word_level = config.model.name in WORD_LEVEL_MODELS

    vocab, tokenizer = None, None
    if is_word_level:
        vocab = Vocabulary.load(f"{config.checkpoint.dir}/vocab.json")
    else:
        from src.embeddings.tokenizer_utils import get_tokenizer

        tokenizer = get_tokenizer(config.dataset.tokenizer)

    _, eval_transform = build_transforms(config)
    dataset_names = [config.dataset.name] if config.dataset.name != "all" else None
    test_dataset = CaptionEvalDataset(
        config.dataset.processed_csv, "test", eval_transform, dataset_names,
        clean_mode="word_level" if is_word_level else "transformer",
    )
    loader = DataLoader(
        test_dataset, batch_size=batch_size or config.training.batch_size, shuffle=False,
        num_workers=config.training.get("num_workers", 4), collate_fn=eval_collate_fn,
    )

    model = build_model(config, vocab_size=len(vocab) if vocab else None, tokenizer=tokenizer)
    load_checkpoint(checkpoint_path, model, map_location=str(device))
    model = model.to(device)
    model.eval()

    decoding_strategies = config.evaluation.get("decoding", ["greedy", "beam"])
    beam_sizes = config.evaluation.get("beam_sizes", [3])

    all_results = {}
    for strategy in decoding_strategies:
        strategy_beam_sizes = beam_sizes if strategy == "beam" else [None]
        for beam_size in strategy_beam_sizes:
            key = f"{strategy}" + (f"_beam{beam_size}" if beam_size else "")
            print(f"[evaluate] decoding with strategy={key}")
            references, hypotheses = decode_split(
                model, config, loader, strategy, beam_size or 1, vocab=vocab, tokenizer=tokenizer, device=device
            )
            all_results[key] = compute_metrics(references, hypotheses, config.evaluation.get("metrics"))

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"[evaluate] results written to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a trained captioning model on the test split.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="results/evaluation.json")
    parser.add_argument("--batch_size", type=int, default=None)
    args = parser.parse_args()
    main(args.config, args.checkpoint, args.output, args.batch_size)
