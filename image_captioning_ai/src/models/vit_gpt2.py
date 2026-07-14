"""Model 4: ViT encoder + GPT-2 decoder, fine-tuned end to end.

    Image -> ViT Encoder -> Projection Layer -> GPT-2 Decoder -> Caption

Built on HuggingFace `VisionEncoderDecoderModel`, which is purpose-built for
exactly this pattern: it wires a vision backbone's patch-token output into a
causal LM's cross-attention layers and, when the encoder/decoder hidden
sizes differ, inserts a learned linear projection (`enc_to_dec_proj`)
automatically -- matching the `model.projection.enabled` auto-toggle in
`configs/vit_gpt2.yaml`. Loss is the standard autoregressive LM loss, computed
by HF internally from `labels` (shifted by one position under the hood).
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class ViTGPT2Captioner(nn.Module):
    def __init__(
        self,
        encoder_pretrained_name: str = "google/vit-base-patch16-224-in21k",
        decoder_pretrained_name: str = "gpt2",
        freeze_encoder: bool = False,
        freeze_decoder: bool = False,
        tokenizer=None,
    ) -> None:
        super().__init__()
        from transformers import GPT2Config, VisionEncoderDecoderModel, ViTConfig

        self.model = VisionEncoderDecoderModel.from_encoder_decoder_pretrained(
            encoder_pretrained_name, decoder_pretrained_name
        )

        assert tokenizer is not None, "ViTGPT2Captioner requires the GPT-2 tokenizer to set special token ids"
        self.model.config.decoder_start_token_id = tokenizer.bos_token_id or tokenizer.eos_token_id
        self.model.config.pad_token_id = tokenizer.pad_token_id
        self.model.config.eos_token_id = tokenizer.eos_token_id
        self.model.decoder.resize_token_embeddings(len(tokenizer))

        if freeze_encoder:
            for p in self.model.encoder.parameters():
                p.requires_grad = False
        if freeze_decoder:
            for p in self.model.decoder.parameters():
                p.requires_grad = False

    def forward(self, pixel_values: torch.Tensor, labels: torch.Tensor, attention_mask: Optional[torch.Tensor] = None):
        """`labels` are the tokenizer's `input_ids` with pad positions set to
        -100 so the LM loss ignores them (done by the caller / trainer)."""
        outputs = self.model(pixel_values=pixel_values, labels=labels, decoder_attention_mask=attention_mask)
        return outputs.loss, outputs.logits

    @torch.no_grad()
    def generate(
        self,
        pixel_values: torch.Tensor,
        max_length: int = 40,
        num_beams: int = 1,
        do_sample: bool = False,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
    ) -> torch.Tensor:
        """Thin wrapper around HF `.generate()` exposing greedy / beam search /
        top-k / nucleus sampling through one call, per the config's
        `evaluation.decoding` options."""
        return self.model.generate(
            pixel_values=pixel_values,
            max_length=max_length,
            num_beams=num_beams,
            do_sample=do_sample,
            top_k=top_k,
            top_p=top_p,
        )
