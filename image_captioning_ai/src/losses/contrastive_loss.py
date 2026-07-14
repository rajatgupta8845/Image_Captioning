"""Symmetric image-text contrastive (InfoNCE / CLIP-style) loss.

Used in Stage 5 (representation alignment) for CLIP-GPT2's optional
contrastive alignment term and for BLIP / BLIP-2's ITC loss.

    sim(i, t)   = cosine_similarity(z_i, z_t)
    L_i2t       = -1/N sum_i log[ exp(sim(i_i,t_i)/tau) / sum_j exp(sim(i_i,t_j)/tau) ]
    L_t2i       = -1/N sum_i log[ exp(sim(t_i,i_i)/tau) / sum_j exp(sim(t_i,i_j)/tau) ]
    L_CLIP      = 1/2 (L_i2t + L_t2i)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ImageTextContrastiveLoss(nn.Module):
    def __init__(self, temperature: float = 0.07, learnable_temperature: bool = False) -> None:
        super().__init__()
        if learnable_temperature:
            self.log_temperature = nn.Parameter(torch.tensor(float(torch.log(torch.tensor(temperature)))))
        else:
            self.log_temperature = None
            self.temperature = temperature

    def _temperature(self) -> torch.Tensor:
        if self.log_temperature is not None:
            return self.log_temperature.exp().clamp(min=1e-3, max=1.0)
        return self.temperature

    def forward(self, image_embeds: torch.Tensor, text_embeds: torch.Tensor) -> torch.Tensor:
        """image_embeds, text_embeds: [B, D]. Assumes matched pair i <-> i is
        the only positive within the batch (standard in-batch negatives)."""
        image_embeds = F.normalize(image_embeds, dim=-1)
        text_embeds = F.normalize(text_embeds, dim=-1)

        temperature = self._temperature()
        logits_per_image = image_embeds @ text_embeds.t() / temperature
        logits_per_text = logits_per_image.t()

        batch_size = image_embeds.size(0)
        targets = torch.arange(batch_size, device=image_embeds.device)

        loss_i2t = F.cross_entropy(logits_per_image, targets)
        loss_t2i = F.cross_entropy(logits_per_text, targets)
        return 0.5 * (loss_i2t + loss_t2i)
