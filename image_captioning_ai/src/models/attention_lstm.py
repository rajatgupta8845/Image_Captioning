"""Model 2: CNN spatial feature map + Bahdanau visual attention + LSTM decoder.

    Image -> CNN Feature Map -> Visual Attention -> LSTM Decoder -> Caption

At every decoding step the model re-attends over the encoder's spatial
regions conditioned on the current hidden state, so different words can
ground themselves in different parts of the image (Xu et al., 2015, "Show,
Attend and Tell"). Returns per-step attention weights so the caller can
apply the doubly-stochastic regularizer (`losses/attention_regularization.py`)
and render attention-overlay visualizations (`evaluation/qualitative_eval.py`).
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from src.models.cnn_lstm import apply_backbone_freezing, build_cnn_backbone


class SpatialCNNEncoder(nn.Module):
    """CNN feature extractor kept as a spatial grid: [B, L, C] region features."""

    def __init__(self, backbone: str = "resnet101", pretrained: bool = True, freeze_backbone: bool = True, fine_tune_from_layer: int = 7, spatial_size: int = 14):
        super().__init__()
        self.backbone, self.feature_dim = build_cnn_backbone(backbone, pretrained)
        apply_backbone_freezing(self.backbone, freeze_backbone, fine_tune_from_layer)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((spatial_size, spatial_size))
        self.spatial_size = spatial_size

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        feature_map = self.backbone(images)              # [B, C, H, W]
        feature_map = self.adaptive_pool(feature_map)     # [B, C, S, S]
        b, c, h, w = feature_map.shape
        return feature_map.view(b, c, h * w).permute(0, 2, 1).contiguous()  # [B, L=S*S, C]


class BahdanauAttention(nn.Module):
    """Additive attention over encoder regions, conditioned on decoder hidden state."""

    def __init__(self, feature_dim: int, hidden_dim: int, attention_dim: int):
        super().__init__()
        self.feature_proj = nn.Linear(feature_dim, attention_dim)
        self.hidden_proj = nn.Linear(hidden_dim, attention_dim)
        self.energy_proj = nn.Linear(attention_dim, 1)

    def forward(self, region_features: torch.Tensor, hidden_state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """region_features: [B, L, C], hidden_state: [B, H] -> (context [B, C], alpha [B, L])."""
        projected_regions = self.feature_proj(region_features)          # [B, L, A]
        projected_hidden = self.hidden_proj(hidden_state).unsqueeze(1)  # [B, 1, A]
        energy = self.energy_proj(torch.tanh(projected_regions + projected_hidden)).squeeze(-1)  # [B, L]
        alpha = torch.softmax(energy, dim=-1)
        context = (region_features * alpha.unsqueeze(-1)).sum(dim=1)    # [B, C]
        return context, alpha


class AttentionLSTMCaptioner(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 300,
        hidden_dim: int = 512,
        attention_dim: int = 512,
        dropout: float = 0.5,
        backbone: str = "resnet101",
        pretrained: bool = True,
        freeze_backbone: bool = True,
        fine_tune_from_layer: int = 7,
        spatial_size: int = 14,
        pad_idx: int = 0,
        pretrained_embeddings: Optional[torch.Tensor] = None,
        freeze_embeddings: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim

        self.encoder = SpatialCNNEncoder(backbone, pretrained, freeze_backbone, fine_tune_from_layer, spatial_size)
        feature_dim = self.encoder.feature_dim

        self.attention = BahdanauAttention(feature_dim, hidden_dim, attention_dim)
        self.init_h = nn.Linear(feature_dim, hidden_dim)
        self.init_c = nn.Linear(feature_dim, hidden_dim)

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(pretrained_embeddings)
        self.embedding.weight.requires_grad = not freeze_embeddings

        # A "gate" (Xu et al.) that lets the decoder down-weight the visual
        # context at steps where the next word is mostly determined by
        # language structure (e.g. function words) rather than image content.
        self.gate = nn.Linear(hidden_dim, feature_dim)

        self.lstm_cell = nn.LSTMCell(embed_dim + feature_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.output_head = nn.Linear(hidden_dim, vocab_size)

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        return self.encoder(images)

    def init_hidden_state(self, encoder_out: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mean_features = encoder_out.mean(dim=1)  # [B, C]
        h0 = torch.tanh(self.init_h(mean_features))
        c0 = torch.tanh(self.init_c(mean_features))
        return h0, c0

    def forward(self, images: torch.Tensor, caption_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Teacher-forced training pass.

        Returns (logits [B, T-1, V], alphas [B, T-1, L]) -- alphas feed the
        attention-regularization loss and attention-map visualizations.
        """
        encoder_out = self.encode(images)               # [B, L, C]
        h, c = self.init_hidden_state(encoder_out)

        decoder_input = caption_ids[:, :-1]
        embedded_seq = self.dropout(self.embedding(decoder_input))  # [B, T-1, E]
        seq_len = decoder_input.size(1)

        all_logits, all_alphas = [], []
        for t in range(seq_len):
            logits, (h, c), alpha = self._step(embedded_seq[:, t, :], h, c, encoder_out)
            all_logits.append(logits)
            all_alphas.append(alpha)

        return torch.stack(all_logits, dim=1), torch.stack(all_alphas, dim=1)

    def _step(self, embedded_token: torch.Tensor, h: torch.Tensor, c: torch.Tensor, encoder_out: torch.Tensor):
        context, alpha = self.attention(encoder_out, h)
        gate = torch.sigmoid(self.gate(h))
        context = gate * context
        lstm_input = torch.cat([embedded_token, context], dim=-1)
        h, c = self.lstm_cell(lstm_input, (h, c))
        logits = self.output_head(self.dropout(h))
        return logits, (h, c), alpha

    def decode_step(
        self,
        prev_tokens: torch.Tensor,
        hidden: Tuple[torch.Tensor, torch.Tensor],
        encoder_out: torch.Tensor,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], Optional[torch.Tensor]]:
        """Single autoregressive step for greedy/beam-search decoding.
        Same signature as `CNNLSTMCaptioner.decode_step` so both models share
        one inference code path; here `encoder_out` is actually used (region
        features) rather than ignored, and the returned alpha is real."""
        h, c = hidden
        embedded_token = self.embedding(prev_tokens)
        logits, (h, c), alpha = self._step(embedded_token, h, c, encoder_out)
        return logits, (h, c), alpha
