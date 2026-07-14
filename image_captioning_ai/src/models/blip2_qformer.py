"""Model 7: frozen vision encoder + Q-Former bridge + (frozen or partially
fine-tuned) causal language model.

    Image -> Frozen Vision Encoder -> Q-Former -> Language Model -> Caption

This is a from-scratch, architecturally-faithful implementation of the
BLIP-2 bridging idea (Li et al., 2023), built to be composable with
arbitrary HF vision encoders and causal LMs (as configured in
`configs/blip2.yaml`) rather than depending on one of the official
pretrained BLIP-2 checkpoints -- those bundle a specific, already-trained
Q-Former + a specific large LM (e.g. OPT-2.7b/6.7b) and are not meant to be
reassembled from other backbones. Building the bridge ourselves is also what
makes the `qformer.*` config block (num_query_tokens, num_layers,
cross_attention_freq, ...) an actual ablation surface rather than a no-op.

Q-Former design: a fixed number of learnable query embeddings pass through
stacked self-attention (queries attend to each other) and, every
`cross_attention_freq` layers, cross-attention to the frozen vision
encoder's patch tokens -- so the queries progressively distill the parts of
the image relevant to captioning into a small, fixed-size set of vectors.
Those vectors are then linearly projected into the language model's
embedding space and used as a soft prompt prefix, the same mechanism as
`clip_gpt2.py`'s prefix tuning.

Simplification (documented, not hidden): true BLIP-2 pretraining also runs
*text* through the Q-Former (for ITC/ITM) via a shared self-attention stack
with a causal text mask. Reproducing that exactly is a substantial addition
of scope; here ITC/ITM instead compare the projected query output against a
pooled text representation taken directly from the language model's input
embeddings, which preserves the three-loss multitask *objective* (ITC + ITM
+ LM) without requiring a second bidirectional text stack.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class QFormerLayer(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, use_cross_attention: bool, ffn_mult: int = 4, dropout: float = 0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.self_attn_norm = nn.LayerNorm(hidden_dim)

        self.use_cross_attention = use_cross_attention
        if use_cross_attention:
            self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
            self.cross_attn_norm = nn.LayerNorm(hidden_dim)

        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * ffn_mult),
            nn.GELU(),
            nn.Linear(hidden_dim * ffn_mult, hidden_dim),
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries: torch.Tensor, vision_features: Optional[torch.Tensor] = None) -> torch.Tensor:
        attn_out, _ = self.self_attn(queries, queries, queries)
        queries = self.self_attn_norm(queries + self.dropout(attn_out))

        if self.use_cross_attention and vision_features is not None:
            cross_out, _ = self.cross_attn(queries, vision_features, vision_features)
            queries = self.cross_attn_norm(queries + self.dropout(cross_out))

        ffn_out = self.ffn(queries)
        queries = self.ffn_norm(queries + self.dropout(ffn_out))
        return queries


class QFormer(nn.Module):
    def __init__(
        self,
        num_query_tokens: int = 32,
        hidden_dim: int = 768,
        num_layers: int = 6,
        num_heads: int = 12,
        cross_attention_freq: int = 2,
        vision_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.query_tokens = nn.Parameter(torch.randn(1, num_query_tokens, hidden_dim) * 0.02)
        self.vision_proj = nn.Identity() if (vision_dim is None or vision_dim == hidden_dim) else nn.Linear(vision_dim, hidden_dim)

        self.layers = nn.ModuleList(
            [
                QFormerLayer(hidden_dim, num_heads, use_cross_attention=(i % cross_attention_freq == 0))
                for i in range(num_layers)
            ]
        )

    def forward(self, vision_features: torch.Tensor) -> torch.Tensor:
        """vision_features: [B, N_patches, vision_dim] -> query output [B, num_query_tokens, hidden_dim]."""
        vision_features = self.vision_proj(vision_features)
        batch_size = vision_features.size(0)
        queries = self.query_tokens.expand(batch_size, -1, -1)
        for layer in self.layers:
            queries = layer(queries, vision_features)
        return queries


class BLIP2QFormerCaptioner(nn.Module):
    def __init__(
        self,
        vision_encoder_name: str = "google/vit-large-patch16-224-in21k",
        language_model_name: str = "gpt2",
        freeze_vision_encoder: bool = True,
        freeze_language_model: bool = True,
        num_query_tokens: int = 32,
        qformer_hidden_dim: int = 768,
        qformer_num_layers: int = 6,
        qformer_num_heads: int = 12,
        cross_attention_freq: int = 2,
        projection_dim: int = 256,
        tokenizer=None,
    ) -> None:
        super().__init__()
        from transformers import AutoModel, AutoModelForCausalLM

        assert tokenizer is not None, "BLIP2QFormerCaptioner requires a tokenizer for the language model"
        self.tokenizer = tokenizer

        self.vision_encoder = AutoModel.from_pretrained(vision_encoder_name)
        if freeze_vision_encoder:
            for p in self.vision_encoder.parameters():
                p.requires_grad = False

        self.language_model = AutoModelForCausalLM.from_pretrained(language_model_name)
        self.language_model.resize_token_embeddings(len(tokenizer))
        if freeze_language_model:
            for p in self.language_model.parameters():
                p.requires_grad = False

        vision_dim = self.vision_encoder.config.hidden_size
        self.qformer = QFormer(
            num_query_tokens=num_query_tokens,
            hidden_dim=qformer_hidden_dim,
            num_layers=qformer_num_layers,
            num_heads=qformer_num_heads,
            cross_attention_freq=cross_attention_freq,
            vision_dim=vision_dim,
        )

        lm_dim = self.language_model.config.hidden_size if hasattr(self.language_model.config, "hidden_size") else self.language_model.config.n_embd
        self.lm_proj = nn.Linear(qformer_hidden_dim, lm_dim)

        self.vision_proj = nn.Linear(qformer_hidden_dim, projection_dim)
        self.text_proj = nn.Linear(lm_dim, projection_dim)
        self.itm_head = nn.Linear(qformer_hidden_dim + lm_dim, 1)

    def encode_vision(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.vision_encoder(pixel_values=pixel_values).last_hidden_state  # [B, N, vision_dim]

    def _get_input_embedding_layer(self) -> nn.Embedding:
        return self.language_model.get_input_embeddings()

    def forward(self, pixel_values: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        """LM captioning forward pass: Q-Former output becomes a soft prefix
        prepended to the caption's token embeddings, mirroring the prefix
        mechanism in `clip_gpt2.py`."""
        vision_features = self.encode_vision(pixel_values)
        query_output = self.qformer(vision_features)          # [B, K, qformer_hidden]
        prefix_embeds = self.lm_proj(query_output)             # [B, K, lm_dim]

        token_embeds = self._get_input_embedding_layer()(input_ids)
        inputs_embeds = torch.cat([prefix_embeds, token_embeds], dim=1)

        prefix_mask = torch.ones(prefix_embeds.shape[:2], dtype=attention_mask.dtype, device=attention_mask.device)
        full_attention_mask = torch.cat([prefix_mask, attention_mask], dim=1)

        ignore = torch.full(prefix_embeds.shape[:2], -100, dtype=torch.long, device=input_ids.device)
        labels = input_ids.masked_fill(attention_mask == 0, -100)
        full_labels = torch.cat([ignore, labels], dim=1)

        outputs = self.language_model(inputs_embeds=inputs_embeds, attention_mask=full_attention_mask, labels=full_labels)
        return outputs.loss, outputs.logits, query_output

    def compute_itc_itm(self, pixel_values: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        vision_features = self.encode_vision(pixel_values)
        query_output = self.qformer(vision_features)
        pooled_query = query_output.mean(dim=1)  # [B, qformer_hidden]

        token_embeds = self._get_input_embedding_layer()(input_ids)
        mask = attention_mask.unsqueeze(-1).float()
        pooled_text = (token_embeds * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)  # [B, lm_dim]

        image_embeds = torch.nn.functional.normalize(self.vision_proj(pooled_query), dim=-1)
        text_embeds = torch.nn.functional.normalize(self.text_proj(pooled_text), dim=-1)

        from src.losses.image_text_matching_loss import build_itm_batch

        image_idx, text_idx, itm_labels = build_itm_batch(pooled_query, pooled_text)
        itm_input = torch.cat([pooled_query[image_idx], pooled_text[text_idx]], dim=-1)
        itm_logits = self.itm_head(itm_input).squeeze(-1)

        return image_embeds, text_embeds, itm_logits, itm_labels

    @torch.no_grad()
    def generate(self, pixel_values: torch.Tensor, max_length: int = 40, num_beams: int = 3, do_sample: bool = False, top_p: Optional[float] = None) -> torch.Tensor:
        vision_features = self.encode_vision(pixel_values)
        query_output = self.qformer(vision_features)
        prefix_embeds = self.lm_proj(query_output)
        attention_mask = torch.ones(prefix_embeds.shape[:2], dtype=torch.long, device=pixel_values.device)
        return self.language_model.generate(
            inputs_embeds=prefix_embeds,
            attention_mask=attention_mask,
            max_new_tokens=max_length,
            num_beams=num_beams,
            do_sample=do_sample,
            top_p=top_p,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
