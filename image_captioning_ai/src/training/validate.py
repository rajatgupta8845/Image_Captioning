"""Validation: loss over the held-out split, plus greedy-decoded caption
generation scored with the full metric suite (BLEU/METEOR/ROUGE-L/CIDEr/SPICE).

Kept separate from `trainer.py` so `evaluation/evaluate.py` (full test-set
evaluation with beam search + all decoding strategies) can reuse the same
generation dispatch logic without depending on `Trainer`.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch

from src.embeddings.vocab import END_IDX, START_IDX
from src.evaluation.metrics import compute_metrics
from src.inference.sampling import greedy_decode_lstm
from src.models import WORD_LEVEL_MODELS


@torch.no_grad()
def compute_val_loss(model, config, val_loss_loader, criteria, device) -> float:
    from src.training.trainer import compute_loss

    model.eval()
    total, count = 0.0, 0
    for batch in val_loss_loader:
        losses = compute_loss(model, batch, config, criteria, device)
        batch_size = batch["image"].size(0)
        total += losses["total"].item() * batch_size
        count += batch_size
    return total / max(count, 1)


@torch.no_grad()
def generate_captions(model, config, val_eval_loader, vocab=None, tokenizer=None, device="cpu", max_samples: Optional[int] = None):
    """Greedy-decode every image in `val_eval_loader`. Returns
    (references, hypotheses, samples) where `samples` is a small list of
    {image_id, prediction, references} dicts for qualitative logging."""
    model.eval()
    name = config.model.name
    max_len = config.dataset.max_caption_length

    references: Dict[str, list] = {}
    hypotheses: Dict[str, str] = {}
    samples = []

    seen = 0
    for batch in val_eval_loader:
        images = batch["image"].to(device)

        if name in WORD_LEVEL_MODELS:
            if name == "transformer_captioner":
                generated = model.generate_greedy(images, START_IDX, END_IDX, max_len)
                captions = [vocab.decode(ids.tolist()) for ids in generated]
            else:
                results = greedy_decode_lstm(model, images, max_len)
                captions = [vocab.decode(r["token_ids"]) for r in results]
        else:
            generated = model.generate(images, max_length=max_len, num_beams=1, do_sample=False)
            captions = tokenizer.batch_decode(generated, skip_special_tokens=True)

        for image_id, refs, hyp in zip(batch["image_id"], batch["references"], captions):
            references[image_id] = refs
            hypotheses[image_id] = hyp.strip()
            if max_samples is None or len(samples) < max_samples:
                samples.append({"image_id": image_id, "prediction": hyp.strip(), "references": refs})

        seen += len(batch["image_id"])
        if max_samples is not None and seen >= max_samples * 4:
            # Metrics are still computed over everything seen so far; this cap
            # only bounds how much of a (potentially huge) val set full
            # per-epoch generation walks, keeping epoch time bounded.
            break

    return references, hypotheses, samples


def run_validation(model, config, val_loss_loader, val_eval_loader, criteria, vocab=None, tokenizer=None, device="cpu") -> dict:
    results: Dict[str, object] = {}
    results["val_loss"] = compute_val_loss(model, config, val_loss_loader, criteria, device)

    if val_eval_loader is not None:
        sample_cap = config.logging.get("sample_captions_per_epoch", 5)
        references, hypotheses, samples = generate_captions(
            model, config, val_eval_loader, vocab=vocab, tokenizer=tokenizer, device=device, max_samples=max(sample_cap, 50)
        )
        metric_scores = compute_metrics(references, hypotheses, config.evaluation.get("metrics"))
        results.update({f"val_{k}": v for k, v in metric_scores.items()})
        results["samples"] = samples[:sample_cap]

    return results
