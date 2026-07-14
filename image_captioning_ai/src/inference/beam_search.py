"""Beam search decoding.

Two code paths, dispatched by model family:

- LSTM family (`cnn_lstm`, `attention_lstm`): both expose `encode`,
  `init_hidden_state`, and a step-wise `decode_step`, so one generic beam
  search loop drives either model (attention weights are collected only
  when the model returns them).
- HF-wrapped transformer family (`vit_gpt2`, `clip_gpt2`, `blip`, `blip2`):
  these already implement `.generate(num_beams=...)` via HuggingFace, so
  `beam_search_hf` is a thin, uniform call-through used so callers do not
  need to special-case each model.

`transformer_captioner` (the from-scratch ViT+decoder model) gets its own
beam search here too, since it neither has a step-wise RNN state nor a HF
`.generate()` -- it recomputes the full decoder forward pass at each beam
expansion step, same tradeoff noted in `models/transformer_captioner.py`.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

from src.embeddings.vocab import END_IDX, START_IDX


@torch.no_grad()
def beam_search_lstm(model, images: torch.Tensor, beam_size: int = 5, max_len: int = 40) -> List[dict]:
    """Beam search for `CNNLSTMCaptioner` / `AttentionLSTMCaptioner`.

    Only supports batch_size=1 per call (beam search branches per-image);
    batch several images by looping at the caller level. Returns a list of
    `beam_size` hypotheses sorted best-first:
        [{"token_ids": [...], "score": float, "alphas": Tensor|None}, ...]
    """
    model.eval()
    assert images.size(0) == 1, "beam_search_lstm processes one image at a time"
    device = images.device

    encoder_out = model.encode(images)
    h, c = model.init_hidden_state(encoder_out)

    # Each beam entry: (token_ids, log_prob, (h, c), alphas_list)
    beams = [([START_IDX], 0.0, (h, c), [])]
    completed = []

    for _ in range(max_len - 1):
        candidates = []
        for token_ids, log_prob, (h, c), alphas_list in beams:
            if token_ids[-1] == END_IDX:
                completed.append((token_ids, log_prob, alphas_list))
                continue

            prev_token = torch.tensor([token_ids[-1]], device=device)
            logits, (h_new, c_new), alpha = model.decode_step(prev_token, (h, c), encoder_out)
            log_probs = F.log_softmax(logits, dim=-1).squeeze(0)  # [V]

            top_log_probs, top_ids = log_probs.topk(beam_size)
            for lp, idx in zip(top_log_probs.tolist(), top_ids.tolist()):
                new_alphas = alphas_list + [alpha.squeeze(0).cpu()] if alpha is not None else alphas_list
                candidates.append((token_ids + [idx], log_prob + lp, (h_new, c_new), new_alphas))

        if not candidates:
            break
        candidates.sort(key=lambda x: x[1], reverse=True)
        beams = candidates[:beam_size]

        if all(b[0][-1] == END_IDX for b in beams):
            completed.extend([(b[0], b[1], b[3]) for b in beams])
            break

    completed.extend([(b[0], b[1], b[3]) for b in beams if b[0][-1] != END_IDX])
    completed.sort(key=lambda x: x[1] / len(x[0]), reverse=True)  # length-normalized

    results = []
    for token_ids, score, alphas_list in completed[:beam_size]:
        results.append(
            {
                "token_ids": token_ids,
                "score": score,
                "alphas": torch.stack(alphas_list) if alphas_list else None,
            }
        )
    return results


@torch.no_grad()
def beam_search_transformer_scratch(model, images: torch.Tensor, beam_size: int = 5, max_len: int = 40) -> List[dict]:
    """Beam search for `TransformerCaptioner` (from-scratch ViT + decoder)."""
    import math

    model.eval()
    assert images.size(0) == 1
    device = images.device
    memory = model.encode(images)

    beams = [([START_IDX], 0.0)]
    completed = []

    for _ in range(max_len - 1):
        candidates = []
        for token_ids, log_prob in beams:
            if token_ids[-1] == END_IDX:
                completed.append((token_ids, log_prob))
                continue

            seq = torch.tensor([token_ids], device=device)
            x = model.token_embedding(seq) * math.sqrt(model.hidden_dim)
            x = model.positional_encoding(x)
            causal_mask = torch.nn.Transformer.generate_square_subsequent_mask(seq.size(1)).to(device)
            decoded = model.transformer_decoder(tgt=x, memory=memory, tgt_mask=causal_mask)
            logits = model.output_head(decoded[:, -1, :]).squeeze(0)
            log_probs = F.log_softmax(logits, dim=-1)

            top_log_probs, top_ids = log_probs.topk(beam_size)
            for lp, idx in zip(top_log_probs.tolist(), top_ids.tolist()):
                candidates.append((token_ids + [idx], log_prob + lp))

        if not candidates:
            break
        candidates.sort(key=lambda x: x[1], reverse=True)
        beams = candidates[:beam_size]
        if all(b[0][-1] == END_IDX for b in beams):
            completed.extend(beams)
            break

    completed.extend([b for b in beams if b[0][-1] != END_IDX])
    completed.sort(key=lambda x: x[1] / len(x[0]), reverse=True)
    return [{"token_ids": ids, "score": score, "alphas": None} for ids, score in completed[:beam_size]]


@torch.no_grad()
def beam_search_hf(model, pixel_values: torch.Tensor, num_beams: int = 5, max_length: int = 40, num_return_sequences: Optional[int] = None) -> torch.Tensor:
    """Thin call-through to a HF-wrapped model's `.generate(num_beams=...)`.
    Works for `ViTGPT2Captioner`, `CLIPGPT2Captioner`, `BLIPFineTuner`,
    `BLIP2QFormerCaptioner` -- all expose `generate(pixel_values, ...)`."""
    return model.generate(pixel_values, max_length=max_length, num_beams=num_beams, do_sample=False)
