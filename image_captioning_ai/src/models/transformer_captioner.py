"""Model 3: from-scratch Vision-Transformer encoder + Transformer decoder.

    Image -> Vision Transformer Encoder -> Cross-Attention Decoder -> Caption

Unlike `vit_gpt2.py` (which fine-tunes pretrained GPT-2 weights), this model
trains its decoder from scratch over the project's manual `Vocabulary`, so it
plugs into the same learnable/Word2Vec/GloVe/FastText embedding options as
the LSTM models. The vision encoder can be any `timm` backbone (ViT, Swin,
ConvNeXt); patch tokens are used as the cross-attention memory.

Caption generation uses causal (subsequent-position) masking so the decoder
only conditions each token on previously generated tokens, exactly as in
standard autoregressive language modeling.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, hidden_dim: int, max_len: int = 64):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, hidden_dim, 2) * (-math.log(10000.0) / hidden_dim))
        pe = torch.zeros(max_len, hidden_dim)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # [1, max_len, H]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class ViTPatchEncoder(nn.Module):
    """Wraps a `timm` backbone (ViT/Swin/ConvNeXt) and exposes its patch-token
    sequence as cross-attention memory for the transformer decoder."""

    def __init__(self, backbone: str = "vit_base_patch16_224", pretrained: bool = True, freeze_backbone: bool = False, hidden_dim: int = 768):
        super().__init__()
        import timm

        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        backbone_dim = self.backbone.num_features
        self.output_proj = nn.Identity() if backbone_dim == hidden_dim else nn.Linear(backbone_dim, hidden_dim)

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        tokens = self.backbone.forward_features(images)  # [B, N(+1 cls), C]
        if tokens.dim() == 4:  # conv-style backbones (ConvNeXt) return [B, C, H, W]
            b, c, h, w = tokens.shape
            tokens = tokens.view(b, c, h * w).permute(0, 2, 1)
        return self.output_proj(tokens)


class TransformerCaptioner(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden_dim: int = 768,
        num_layers: int = 6,
        num_heads: int = 8,
        ffn_dim: int = 2048,
        dropout: float = 0.1,
        max_position_embeddings: int = 64,
        backbone: str = "vit_base_patch16_224",
        pretrained: bool = True,
        freeze_backbone: bool = False,
        pad_idx: int = 0,
        pretrained_embeddings: Optional[torch.Tensor] = None,
        freeze_embeddings: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.pad_idx = pad_idx

        self.vision_encoder = ViTPatchEncoder(backbone, pretrained, freeze_backbone, hidden_dim)

        self.token_embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx=pad_idx)
        if pretrained_embeddings is not None:
            self.token_embedding.weight.data.copy_(pretrained_embeddings)
        self.token_embedding.weight.requires_grad = not freeze_embeddings

        self.positional_encoding = SinusoidalPositionalEncoding(hidden_dim, max_position_embeddings)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim, nhead=num_heads, dim_feedforward=ffn_dim, dropout=dropout, batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.output_head = nn.Linear(hidden_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        return self.vision_encoder(images)

    def forward(self, images: torch.Tensor, caption_ids: torch.Tensor) -> torch.Tensor:
        """Teacher-forced training pass; returns logits [B, T-1, V]."""
        memory = self.encode(images)
        decoder_input = caption_ids[:, :-1]

        x = self.token_embedding(decoder_input) * math.sqrt(self.hidden_dim)
        x = self.dropout(self.positional_encoding(x))

        causal_mask = nn.Transformer.generate_square_subsequent_mask(decoder_input.size(1)).to(x.device)
        padding_mask = decoder_input == self.pad_idx

        decoded = self.transformer_decoder(
            tgt=x, memory=memory, tgt_mask=causal_mask, tgt_key_padding_mask=padding_mask
        )
        return self.output_head(decoded)

    @torch.no_grad()
    def generate_greedy(self, images: torch.Tensor, start_idx: int, end_idx: int, max_len: int = 40) -> torch.Tensor:
        """Autoregressive greedy decoding. Recomputes the full forward pass at
        each step (no KV cache) -- simple and correct, traded off against
        decode speed; acceptable at the batch sizes this project targets. See
        README "Expected limitations" for the O(T^2) note."""
        self.eval()
        memory = self.encode(images)
        batch_size = images.size(0)
        device = images.device

        generated = torch.full((batch_size, 1), start_idx, dtype=torch.long, device=device)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

        for _ in range(max_len - 1):
            x = self.token_embedding(generated) * math.sqrt(self.hidden_dim)
            x = self.positional_encoding(x)
            causal_mask = nn.Transformer.generate_square_subsequent_mask(generated.size(1)).to(device)
            decoded = self.transformer_decoder(tgt=x, memory=memory, tgt_mask=causal_mask)
            next_token_logits = self.output_head(decoded[:, -1, :])
            next_token = next_token_logits.argmax(dim=-1)

            next_token = torch.where(finished, torch.full_like(next_token, self.pad_idx), next_token)
            generated = torch.cat([generated, next_token.unsqueeze(1)], dim=1)
            finished = finished | (next_token == end_idx)
            if finished.all():
                break

        return generated
