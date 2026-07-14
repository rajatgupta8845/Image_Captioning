"""Doubly-stochastic attention regularization for the attention-LSTM decoder.

Show, Attend and Tell (Xu et al., 2015) style penalty: encourages the model
to eventually attend to *every* spatial region roughly once over the course
of generating a caption, rather than collapsing attention onto a small
subset of regions and ignoring the rest.

    L_ATT = sum_i (1 - sum_t alpha_ti)^2

Final attention-model loss: L = L_CE + lambda * L_ATT
"""
from __future__ import annotations

import torch
import torch.nn as nn


class AttentionRegularizationLoss(nn.Module):
    def __init__(self, lambda_weight: float = 1.0) -> None:
        super().__init__()
        self.lambda_weight = lambda_weight

    def forward(self, alphas: torch.Tensor) -> torch.Tensor:
        """alphas: [B, T, L] attention weights (already softmax-normalized
        over L regions at every decoding step t)."""
        region_coverage = alphas.sum(dim=1)  # [B, L], total attention mass per region
        penalty = ((1.0 - region_coverage) ** 2).sum(dim=1)  # [B]
        return self.lambda_weight * penalty.mean()
