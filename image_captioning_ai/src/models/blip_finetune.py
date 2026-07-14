"""Model 6: fine-tuning HuggingFace BLIP for captioning + retrieval.

    Image -> Vision Encoder -> Multimodal Encoder/Decoder -> Caption

Wraps `BlipForConditionalGeneration` (vision tower + causal text decoder,
`Salesforce/blip-image-captioning-base` by default) for the LM captioning
loss and generation, and adds two lightweight trainable heads on top so the
model can also be supervised with the other two losses from the original
BLIP paper:

    - ITC (image-text contrastive): projects pooled vision features and a
      pooled text representation into a shared space for InfoNCE.
    - ITM (image-text matching): a binary head over the concatenated
      pooled vision/text representation.

Implementation note / simplification: the original BLIP uses a *separate*
bidirectional text encoder for its ITC/ITM towers, alongside the causal text
decoder used for captioning. `BlipForConditionalGeneration` only ships the
vision tower + causal decoder, so this module reuses the causal decoder's
last-token hidden state (GPT-style pooling) as the text representation for
ITC/ITM instead of loading a second bidirectional text encoder. This keeps
fine-tuning to a single checkpoint and stays faithful to the three-loss
multitask *objective*, at the cost of not exactly reproducing BLIP's
original dual-text-encoder architecture.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class BLIPFineTuner(nn.Module):
    def __init__(
        self,
        pretrained_name: str = "Salesforce/blip-image-captioning-base",
        freeze_vision_encoder: bool = False,
        freeze_text_decoder: bool = False,
        projection_dim: int = 256,
    ) -> None:
        super().__init__()
        from transformers import BlipForConditionalGeneration

        self.blip = BlipForConditionalGeneration.from_pretrained(pretrained_name)

        if freeze_vision_encoder:
            for p in self.blip.vision_model.parameters():
                p.requires_grad = False
        if freeze_text_decoder:
            for p in self.blip.text_decoder.parameters():
                p.requires_grad = False

        vision_hidden = self.blip.config.vision_config.hidden_size
        text_hidden = self.blip.config.text_config.hidden_size

        self.vision_proj = nn.Linear(vision_hidden, projection_dim)
        self.text_proj = nn.Linear(text_hidden, projection_dim)
        self.itm_head = nn.Linear(vision_hidden + text_hidden, 1)

    def encode_vision(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Pooled vision features, [B, vision_hidden]."""
        vision_outputs = self.blip.vision_model(pixel_values=pixel_values)
        return vision_outputs.last_hidden_state.mean(dim=1)

    def encode_text_causal(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Pooled text representation from BLIP's causal decoder, taken at
        each sequence's last non-pad position (GPT-style pooling)."""
        hidden_states = self.blip.text_decoder.bert(
            input_ids=input_ids, attention_mask=attention_mask, return_dict=True
        ).last_hidden_state
        last_token_idx = attention_mask.sum(dim=1) - 1
        batch_idx = torch.arange(input_ids.size(0), device=input_ids.device)
        return hidden_states[batch_idx, last_token_idx]

    def compute_itc_itm(self, pixel_values: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        vision_feat = self.encode_vision(pixel_values)
        text_feat = self.encode_text_causal(input_ids, attention_mask)

        image_embeds = torch.nn.functional.normalize(self.vision_proj(vision_feat), dim=-1)
        text_embeds = torch.nn.functional.normalize(self.text_proj(text_feat), dim=-1)

        from src.losses.image_text_matching_loss import build_itm_batch

        image_idx, text_idx, itm_labels = build_itm_batch(vision_feat, text_feat)
        itm_input = torch.cat([vision_feat[image_idx], text_feat[text_idx]], dim=-1)
        itm_logits = self.itm_head(itm_input).squeeze(-1)

        return image_embeds, text_embeds, itm_logits, itm_labels

    def forward_lm(self, pixel_values: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        """Standard BLIP captioning forward pass -> LM loss + logits."""
        outputs = self.blip(pixel_values=pixel_values, input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
        return outputs.loss, outputs.logits

    @torch.no_grad()
    def generate(self, pixel_values: torch.Tensor, max_length: int = 40, num_beams: int = 3, do_sample: bool = False, top_p: Optional[float] = None) -> torch.Tensor:
        return self.blip.generate(
            pixel_values=pixel_values, max_length=max_length, num_beams=num_beams, do_sample=do_sample, top_p=top_p
        )
