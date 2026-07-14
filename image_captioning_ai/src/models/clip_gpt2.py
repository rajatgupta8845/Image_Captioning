"""Model 5: CLIP image encoder -> soft-prompt prefix -> GPT-2 decoder.

    Image -> CLIP Image Encoder -> Projection Prefix -> GPT-2 -> Caption

Follows the "ClipCap" prefix-tuning recipe (Mokady et al., 2021): the CLIP
image embedding is projected into `num_prefix_tokens` soft embeddings that
live in GPT-2's own input-embedding space, then prepended to the caption's
token embeddings. GPT-2 attends over this visual prefix like it would any
other context tokens -- no architectural changes to GPT-2 itself are needed,
which is what makes prefix tuning cheap to train (CLIP is typically frozen;
only the projection, and optionally GPT-2, are updated).

Loss is standard LM loss over the caption portion (prefix positions are
masked out of the labels). Optionally add an image-text contrastive term
(Stage 5) using CLIP's own image/text encoders for alignment supervision --
this does not change captioning behavior directly but regularizes the
projected prefix to stay close to CLIP's semantic space.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class MLPPrefixMapper(nn.Module):
    def __init__(self, clip_dim: int, gpt2_dim: int, num_prefix_tokens: int):
        super().__init__()
        self.num_prefix_tokens = num_prefix_tokens
        self.gpt2_dim = gpt2_dim
        hidden = (clip_dim + gpt2_dim * num_prefix_tokens) // 2
        self.net = nn.Sequential(
            nn.Linear(clip_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, gpt2_dim * num_prefix_tokens),
        )

    def forward(self, clip_embeds: torch.Tensor) -> torch.Tensor:
        out = self.net(clip_embeds)
        return out.view(-1, self.num_prefix_tokens, self.gpt2_dim)


class TransformerPrefixMapper(nn.Module):
    """Alternative mapper: a small transformer refines `num_prefix_tokens`
    learned query embeddings by cross-attending to the (single-vector) CLIP
    embedding, giving the projection more capacity than a plain MLP."""

    def __init__(self, clip_dim: int, gpt2_dim: int, num_prefix_tokens: int, num_layers: int = 4, num_heads: int = 8):
        super().__init__()
        self.num_prefix_tokens = num_prefix_tokens
        self.clip_proj = nn.Linear(clip_dim, gpt2_dim)
        self.queries = nn.Parameter(torch.randn(num_prefix_tokens, gpt2_dim) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(d_model=gpt2_dim, nhead=num_heads, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, clip_embeds: torch.Tensor) -> torch.Tensor:
        batch_size = clip_embeds.size(0)
        clip_token = self.clip_proj(clip_embeds).unsqueeze(1)          # [B, 1, D]
        queries = self.queries.unsqueeze(0).expand(batch_size, -1, -1)  # [B, K, D]
        sequence = torch.cat([clip_token, queries], dim=1)
        encoded = self.transformer(sequence)
        return encoded[:, 1:, :]  # drop the CLIP-embedding token, keep the K prefix tokens


class CLIPGPT2Captioner(nn.Module):
    def __init__(
        self,
        clip_pretrained_name: str = "openai/clip-vit-base-patch32",
        gpt2_pretrained_name: str = "gpt2",
        num_prefix_tokens: int = 10,
        mapping_type: str = "mlp",
        freeze_clip: bool = True,
        freeze_gpt2: bool = False,
        tokenizer=None,
    ) -> None:
        super().__init__()
        from transformers import CLIPModel, GPT2LMHeadModel

        assert tokenizer is not None, "CLIPGPT2Captioner requires the GPT-2 tokenizer"
        self.tokenizer = tokenizer

        self.clip_model = CLIPModel.from_pretrained(clip_pretrained_name)
        self.gpt2 = GPT2LMHeadModel.from_pretrained(gpt2_pretrained_name)
        self.gpt2.resize_token_embeddings(len(tokenizer))

        if freeze_clip:
            for p in self.clip_model.parameters():
                p.requires_grad = False
        if freeze_gpt2:
            for p in self.gpt2.parameters():
                p.requires_grad = False

        clip_dim = self.clip_model.config.projection_dim
        gpt2_dim = self.gpt2.config.n_embd
        self.num_prefix_tokens = num_prefix_tokens

        if mapping_type == "mlp":
            self.prefix_mapper = MLPPrefixMapper(clip_dim, gpt2_dim, num_prefix_tokens)
        elif mapping_type == "transformer":
            self.prefix_mapper = TransformerPrefixMapper(clip_dim, gpt2_dim, num_prefix_tokens)
        else:
            raise ValueError(f"Unsupported mapping_type '{mapping_type}'")

    def encode_image(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """L2-normalized CLIP image embedding, [B, clip_dim]."""
        image_features = self.clip_model.get_image_features(pixel_values=pixel_values)
        return image_features / image_features.norm(dim=-1, keepdim=True)

    def encode_text_clip(self, captions) -> torch.Tensor:
        """CLIP text embeddings for the optional contrastive alignment loss
        (Stage 5) -- uses CLIP's own tokenizer/text tower, independent of the
        GPT-2 tokenizer used for caption generation."""
        from transformers import CLIPTokenizer

        if not hasattr(self, "_clip_tokenizer"):
            self._clip_tokenizer = CLIPTokenizer.from_pretrained(self.clip_model.name_or_path)
        inputs = self._clip_tokenizer(captions, padding=True, truncation=True, return_tensors="pt").to(
            next(self.parameters()).device
        )
        text_features = self.clip_model.get_text_features(**inputs)
        return text_features / text_features.norm(dim=-1, keepdim=True)

    def forward(self, pixel_values: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        """Teacher-forced LM loss with the visual prefix prepended.

        `input_ids`/`attention_mask` are GPT-2-tokenizer outputs for the
        caption (no manual <start>/<end> needed -- GPT-2's EOS plays that role).
        """
        clip_embeds = self.encode_image(pixel_values)
        prefix_embeds = self.prefix_mapper(clip_embeds)  # [B, K, gpt2_dim]

        token_embeds = self.gpt2.transformer.wte(input_ids)  # [B, T, gpt2_dim]
        inputs_embeds = torch.cat([prefix_embeds, token_embeds], dim=1)

        prefix_mask = torch.ones(prefix_embeds.shape[:2], dtype=attention_mask.dtype, device=attention_mask.device)
        full_attention_mask = torch.cat([prefix_mask, attention_mask], dim=1)

        # Labels: ignore the prefix positions and any GPT-2 pad tokens.
        ignore = torch.full(prefix_embeds.shape[:2], -100, dtype=torch.long, device=input_ids.device)
        labels = input_ids.masked_fill(attention_mask == 0, -100)
        full_labels = torch.cat([ignore, labels], dim=1)

        outputs = self.gpt2(inputs_embeds=inputs_embeds, attention_mask=full_attention_mask, labels=full_labels)
        return outputs.loss, outputs.logits, clip_embeds

    @torch.no_grad()
    def generate(self, pixel_values: torch.Tensor, max_length: int = 40, num_beams: int = 1, do_sample: bool = False, top_k: Optional[int] = None, top_p: Optional[float] = None) -> torch.Tensor:
        clip_embeds = self.encode_image(pixel_values)
        prefix_embeds = self.prefix_mapper(clip_embeds)
        attention_mask = torch.ones(prefix_embeds.shape[:2], dtype=torch.long, device=pixel_values.device)
        return self.gpt2.generate(
            inputs_embeds=prefix_embeds,
            attention_mask=attention_mask,
            max_new_tokens=max_length,
            num_beams=num_beams,
            do_sample=do_sample,
            top_k=top_k,
            top_p=top_p,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
