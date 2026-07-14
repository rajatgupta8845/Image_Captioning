"""Token-level captioning loss shared by every architecture.

For CNN-LSTM / attention-LSTM this is the cross-entropy over a fixed
word-level vocabulary. For transformer decoders (ViT-GPT2, CLIP-GPT2,
transformer_captioner) the *same* class is used as the autoregressive
language-modeling loss -- shifting logits/targets by one position is the
caller's responsibility (see `training/trainer.py`), since the shift
convention differs slightly between a from-scratch LSTM (no shift needed,
targets are already offset by construction) and a HF causal LM (labels are
the input_ids themselves, and HF's shift happens either internally or here
depending on whether we use the HF `.loss` directly).

    L_CE = - sum_t log P(y_t | y_<t, I)
"""
from __future__ import annotations

import torch
import torch.nn as nn


class CaptionCrossEntropyLoss(nn.Module):
    """Cross-entropy over vocabulary logits, ignoring <pad> positions."""

    def __init__(self, pad_idx: int = 0, label_smoothing: float = 0.1) -> None:
        super().__init__()
        self.criterion = nn.CrossEntropyLoss(ignore_index=pad_idx, label_smoothing=label_smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """logits: [B, T, V], targets: [B, T] token ids (pad-filled)."""
        vocab_size = logits.size(-1)
        return self.criterion(logits.reshape(-1, vocab_size), targets.reshape(-1))


class LabelSmoothingCELoss(nn.Module):
    """Manual label-smoothing implementation, kept for architectures where we
    want smoothing applied *before* an external HF loss (e.g. debugging a
    custom transformer decoder) rather than relying on `nn.CrossEntropyLoss`."""

    def __init__(self, vocab_size: int, pad_idx: int = 0, smoothing: float = 0.1) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.pad_idx = pad_idx
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = torch.log_softmax(logits.reshape(-1, self.vocab_size), dim=-1)
        targets = targets.reshape(-1)
        mask = targets != self.pad_idx

        true_dist = torch.full_like(log_probs, self.smoothing / (self.vocab_size - 1))
        true_dist.scatter_(1, targets.unsqueeze(1), self.confidence)
        loss = -(true_dist * log_probs).sum(dim=1)
        return (loss * mask).sum() / mask.sum().clamp(min=1)
