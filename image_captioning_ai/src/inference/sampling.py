"""Greedy decoding, top-k sampling, and nucleus (top-p) sampling.

LSTM-family models (`cnn_lstm`, `attention_lstm`) get hand-rolled
step-by-step implementations here, driven through the same `encode` /
`init_hidden_state` / `decode_step` interface used by `beam_search.py`.
HF-wrapped transformer models delegate to `.generate(do_sample=...)`, which
already implements temperature/top-k/top-p sampling correctly -- there is no
value in reimplementing that path by hand.
"""
from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn.functional as F

from src.embeddings.vocab import END_IDX, START_IDX


@torch.no_grad()
def greedy_decode_lstm(model, images: torch.Tensor, max_len: int = 40) -> List[dict]:
    """Batched greedy decoding for the LSTM family. Returns one hypothesis
    per image: [{"token_ids": [...], "alphas": Tensor|None}, ...]."""
    model.eval()
    batch_size = images.size(0)
    device = images.device

    encoder_out = model.encode(images)
    hidden = model.init_hidden_state(encoder_out)

    tokens = torch.full((batch_size,), START_IDX, dtype=torch.long, device=device)
    sequences = [[START_IDX] for _ in range(batch_size)]
    alphas_per_sample = [[] for _ in range(batch_size)]
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

    for _ in range(max_len - 1):
        logits, hidden, alpha = model.decode_step(tokens, hidden, encoder_out)
        next_tokens = logits.argmax(dim=-1)
        next_tokens = torch.where(finished, torch.full_like(next_tokens, END_IDX), next_tokens)

        for i in range(batch_size):
            if not finished[i]:
                sequences[i].append(next_tokens[i].item())
                if alpha is not None:
                    alphas_per_sample[i].append(alpha[i].cpu())

        finished = finished | (next_tokens == END_IDX)
        tokens = next_tokens
        if finished.all():
            break

    return [
        {"token_ids": seq, "alphas": torch.stack(alphas_per_sample[i]) if alphas_per_sample[i] else None}
        for i, seq in enumerate(sequences)
    ]


def _filter_top_k_top_p(logits: torch.Tensor, top_k: Optional[int], top_p: Optional[float]) -> torch.Tensor:
    """Apply top-k and/or nucleus (top-p) filtering to a [B, V] logits tensor,
    setting filtered-out positions to -inf so softmax assigns them ~0 mass."""
    logits = logits.clone()

    if top_k is not None and top_k > 0:
        top_k = min(top_k, logits.size(-1))
        kth_value = torch.topk(logits, top_k, dim=-1).values[:, -1, None]
        logits[logits < kth_value] = float("-inf")

    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_mask = cumulative_probs > top_p
        sorted_mask[:, 1:] = sorted_mask[:, :-1].clone()  # keep first token above threshold
        sorted_mask[:, 0] = False
        mask = sorted_mask.scatter(1, sorted_idx, sorted_mask)
        logits[mask] = float("-inf")

    return logits


@torch.no_grad()
def sample_decode_lstm(
    model,
    images: torch.Tensor,
    max_len: int = 40,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
) -> List[dict]:
    """Batched top-k / nucleus sampling for the LSTM family. Also used as the
    "sampled caption" half of self-critical sequence training (Stage 10),
    where `sampled_log_probs` from the returned trajectory feeds `SelfCriticalLoss`."""
    model.eval()
    batch_size = images.size(0)
    device = images.device

    encoder_out = model.encode(images)
    hidden = model.init_hidden_state(encoder_out)

    tokens = torch.full((batch_size,), START_IDX, dtype=torch.long, device=device)
    sequences = [[START_IDX] for _ in range(batch_size)]
    log_prob_sums = torch.zeros(batch_size, device=device)
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

    for _ in range(max_len - 1):
        logits, hidden, _ = model.decode_step(tokens, hidden, encoder_out)
        logits = logits / max(temperature, 1e-5)
        logits = _filter_top_k_top_p(logits, top_k, top_p)

        probs = F.softmax(logits, dim=-1)
        next_tokens = torch.multinomial(probs, num_samples=1).squeeze(-1)
        step_log_probs = F.log_softmax(logits, dim=-1).gather(1, next_tokens.unsqueeze(1)).squeeze(1)

        next_tokens = torch.where(finished, torch.full_like(next_tokens, END_IDX), next_tokens)
        log_prob_sums = log_prob_sums + torch.where(finished, torch.zeros_like(step_log_probs), step_log_probs)

        for i in range(batch_size):
            if not finished[i]:
                sequences[i].append(next_tokens[i].item())

        finished = finished | (next_tokens == END_IDX)
        tokens = next_tokens
        if finished.all():
            break

    return [{"token_ids": seq, "log_prob_sum": log_prob_sums[i]} for i, seq in enumerate(sequences)]


@torch.no_grad()
def sample_decode_hf(model, pixel_values: torch.Tensor, max_length: int = 40, do_sample: bool = True, top_k: int = 50, top_p: float = 0.9) -> torch.Tensor:
    """Top-k / nucleus sampling for HF-wrapped models via `.generate()`."""
    return model.generate(pixel_values, max_length=max_length, num_beams=1, do_sample=do_sample, top_k=top_k, top_p=top_p)
