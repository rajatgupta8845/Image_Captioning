"""Model 1: CNN encoder + LSTM decoder baseline ("Show and Tell" style).

    Image -> CNN Encoder -> Feature Projection -> LSTM Decoder -> Caption

The encoder collapses each image to a single global feature vector (global
average pooling), which seeds the LSTM's initial hidden/cell state. This is
the simplest architecture in the project and the fastest to iterate on --
it is the reference baseline every other model is compared against.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torchvision.models as tv_models

_BACKBONE_FEATURE_DIMS = {
    "resnet50": 2048,
    "resnet101": 2048,
    "densenet121": 1024,
    "efficientnet_b0": 1280,
}


def build_cnn_backbone(name: str, pretrained: bool = True) -> Tuple[nn.Module, int]:
    """Return (feature_extractor, feature_dim) with the classification head removed.

    `feature_extractor(images)` yields spatial feature maps [B, C, H, W] --
    callers that want a single vector apply global average pooling
    themselves (see `CNNEncoder`), and callers that want per-region features
    (attention models) use the map directly.
    """
    weights_arg = "DEFAULT" if pretrained else None
    if name == "resnet50":
        net = tv_models.resnet50(weights=weights_arg)
        modules = list(net.children())[:-2]  # drop avgpool + fc
    elif name == "resnet101":
        net = tv_models.resnet101(weights=weights_arg)
        modules = list(net.children())[:-2]
    elif name == "densenet121":
        net = tv_models.densenet121(weights=weights_arg)
        modules = [net.features]
    elif name == "efficientnet_b0":
        net = tv_models.efficientnet_b0(weights=weights_arg)
        modules = [net.features]
    else:
        raise ValueError(f"Unsupported CNN backbone '{name}'")

    feature_extractor = nn.Sequential(*modules)
    return feature_extractor, _BACKBONE_FEATURE_DIMS[name]


def apply_backbone_freezing(backbone: nn.Module, freeze_backbone: bool, fine_tune_from_layer: int) -> None:
    """Freeze the backbone entirely, or freeze only its early layers.

    `fine_tune_from_layer` is a top-level child index into `backbone`: layers
    with index >= this value stay trainable. This lets deeper (more
    task-specific) layers adapt while cheap, generic early layers stay fixed
    -- standard transfer-learning practice for a small captioning dataset.
    """
    children = list(backbone.children())
    for i, child in enumerate(children):
        requires_grad = (not freeze_backbone) or (i >= fine_tune_from_layer)
        for p in child.parameters():
            p.requires_grad = requires_grad


class CNNEncoder(nn.Module):
    """Global-average-pooled CNN feature extractor -> single vector per image."""

    def __init__(self, backbone: str = "resnet50", pretrained: bool = True, freeze_backbone: bool = True, fine_tune_from_layer: int = 7):
        super().__init__()
        self.backbone, self.feature_dim = build_cnn_backbone(backbone, pretrained)
        apply_backbone_freezing(self.backbone, freeze_backbone, fine_tune_from_layer)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        feature_map = self.backbone(images)          # [B, C, H, W]
        pooled = self.pool(feature_map).flatten(1)    # [B, C]
        return pooled


class CNNLSTMCaptioner(nn.Module):
    """Show-and-Tell-style captioner: image vector seeds the LSTM's (h0, c0)."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 300,
        hidden_dim: int = 512,
        num_layers: int = 1,
        dropout: float = 0.5,
        backbone: str = "resnet50",
        pretrained: bool = True,
        freeze_backbone: bool = True,
        fine_tune_from_layer: int = 7,
        pad_idx: int = 0,
        pretrained_embeddings: Optional[torch.Tensor] = None,
        freeze_embeddings: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.encoder = CNNEncoder(backbone, pretrained, freeze_backbone, fine_tune_from_layer)
        self.init_h = nn.Linear(self.encoder.feature_dim, hidden_dim * num_layers)
        self.init_c = nn.Linear(self.encoder.feature_dim, hidden_dim * num_layers)

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(pretrained_embeddings)
        self.embedding.weight.requires_grad = not freeze_embeddings

        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers, dropout=dropout if num_layers > 1 else 0.0, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.output_head = nn.Linear(hidden_dim, vocab_size)

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        return self.encoder(images)

    def init_hidden_state(self, encoder_out: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = encoder_out.size(0)
        h0 = torch.tanh(self.init_h(encoder_out)).view(batch_size, self.num_layers, self.hidden_dim).transpose(0, 1).contiguous()
        c0 = torch.tanh(self.init_c(encoder_out)).view(batch_size, self.num_layers, self.hidden_dim).transpose(0, 1).contiguous()
        return h0, c0

    def forward(self, images: torch.Tensor, caption_ids: torch.Tensor) -> torch.Tensor:
        """Teacher-forced training pass.

        caption_ids: [B, T] = <start> w1 ... wn <end> <pad>...
        Returns logits [B, T-1, V] predicting tokens[:, 1:] from tokens[:, :-1].
        """
        encoder_out = self.encode(images)
        h0, c0 = self.init_hidden_state(encoder_out)

        decoder_input = caption_ids[:, :-1]
        embedded = self.dropout(self.embedding(decoder_input))
        outputs, _ = self.lstm(embedded, (h0, c0))
        logits = self.output_head(self.dropout(outputs))
        return logits

    def decode_step(
        self,
        prev_tokens: torch.Tensor,
        hidden: Tuple[torch.Tensor, torch.Tensor],
        encoder_out: torch.Tensor,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], Optional[torch.Tensor]]:
        """Single autoregressive step, used by greedy/beam-search decoding.

        `encoder_out` is accepted (and ignored) for interface parity with
        `AttentionLSTMCaptioner.decode_step`, so `inference/beam_search.py`
        can drive both architectures through one code path.
        """
        embedded = self.embedding(prev_tokens).unsqueeze(1)  # [B, 1, E]
        output, hidden = self.lstm(embedded, hidden)
        logits = self.output_head(output.squeeze(1))
        return logits, hidden, None
