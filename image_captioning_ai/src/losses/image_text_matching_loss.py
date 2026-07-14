"""Image-text matching (ITM) loss for BLIP / BLIP-2 multitask training.

Binary classification: does this image match this caption?

    L_ITM = -[y log(p) + (1-y) log(1-p)],  y=1 for matched pairs, y=0 otherwise

Positives are the ground-truth pairs in the batch; negatives are typically
*hard* negatives -- captions that are textually close to the true caption's
topic but paired with the wrong image -- rather than random pairs, since
random negatives are trivially easy and stop teaching the model anything
past the first few epochs.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ImageTextMatchingLoss(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, matching_logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """matching_logits: [N] raw (pre-sigmoid) scores. labels: [N] in {0, 1}."""
        return F.binary_cross_entropy_with_logits(matching_logits, labels.float())


@torch.no_grad()
def sample_hard_negative_indices(image_embeds: torch.Tensor, text_embeds: torch.Tensor) -> torch.Tensor:
    """For each anchor image, pick the *hardest* in-batch negative caption:
    the highest-similarity caption that is not its own match.

    Returns a [B] index tensor `neg_idx` such that `text_embeds[neg_idx[i]]`
    is a hard negative for `image_embeds[i]`.
    """
    image_embeds = F.normalize(image_embeds, dim=-1)
    text_embeds = F.normalize(text_embeds, dim=-1)
    sim = image_embeds @ text_embeds.t()  # [B, B]

    batch_size = sim.size(0)
    sim.fill_diagonal_(float("-inf"))  # exclude the true match
    neg_idx = sim.argmax(dim=1)
    return neg_idx


def build_itm_batch(image_embeds: torch.Tensor, text_embeds: torch.Tensor):
    """Construct a balanced ITM batch: every positive pair plus one hard
    negative pair per anchor, returning (image_idx, text_idx, labels)."""
    batch_size = image_embeds.size(0)
    device = image_embeds.device
    pos_idx = torch.arange(batch_size, device=device)
    neg_idx = sample_hard_negative_indices(image_embeds, text_embeds)

    image_idx = torch.cat([pos_idx, pos_idx])
    text_idx = torch.cat([pos_idx, neg_idx])
    labels = torch.cat([torch.ones(batch_size, device=device), torch.zeros(batch_size, device=device)])
    return image_idx, text_idx, labels
