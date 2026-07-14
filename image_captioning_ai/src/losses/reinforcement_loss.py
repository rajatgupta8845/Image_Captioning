"""Self-Critical Sequence Training (SCST) loss for RL fine-tuning (Stage 10).

Supervised (teacher-forced) cross-entropy optimizes next-token likelihood,
which is not the same objective as the evaluation metric (CIDEr etc.) and
suffers from exposure bias. SCST directly optimizes a sequence-level reward
by comparing a *sampled* caption against the model's own *greedy* decode,
which serves as a variance-reducing baseline (hence "self-critical" -- no
separate value network is needed).

    reward advantage: A = r(sampled_caption) - r(greedy_caption)
    L_RL = -A * sum_t log P(y_t^sampled | y_<t^sampled, I)

Final fine-tuning objective (blends back toward supervised LM loss to avoid
degenerate/ungrammatical captions that happen to score well on the reward
metric alone):

    L = alpha * L_LM + (1 - alpha) * L_RL
"""
from __future__ import annotations

import torch
import torch.nn as nn


class SelfCriticalLoss(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(
        self,
        sampled_log_probs: torch.Tensor,
        reward_sampled: torch.Tensor,
        reward_greedy: torch.Tensor,
    ) -> torch.Tensor:
        """
        sampled_log_probs: [B] sum of log P(token) over the sampled sequence
            (mask out <pad> positions before summing).
        reward_sampled, reward_greedy: [B] scalar sequence-level reward
            (e.g. CIDEr) computed externally via `evaluation.metrics`.
        """
        advantage = (reward_sampled - reward_greedy).detach()
        return -(advantage * sampled_log_probs).mean()


class SCSTCombinedLoss(nn.Module):
    """L = alpha * L_LM + (1 - alpha) * L_RL, per Stage 10 of the training spec."""

    def __init__(self, alpha: float = 0.7) -> None:
        super().__init__()
        self.alpha = alpha
        self.scst = SelfCriticalLoss()

    def forward(
        self,
        lm_loss: torch.Tensor,
        sampled_log_probs: torch.Tensor,
        reward_sampled: torch.Tensor,
        reward_greedy: torch.Tensor,
    ) -> torch.Tensor:
        rl_loss = self.scst(sampled_log_probs, reward_sampled, reward_greedy)
        return self.alpha * lm_loss + (1.0 - self.alpha) * rl_loss
