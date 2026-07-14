"""Model registry / factory.

`build_model(config, ...)` is the single entry point every training,
evaluation, inference, and deployment script uses to instantiate a model
from a config file -- this is what makes model choice a config-file
decision (`model.name`) rather than something scattered across scripts.
"""
from __future__ import annotations

from typing import Optional

import torch

from src.utils.config import ConfigDict

WORD_LEVEL_MODELS = {"cnn_lstm", "attention_lstm", "transformer_captioner"}
HUGGINGFACE_MODELS = {"vit_gpt2", "clip_gpt2", "blip", "blip2"}
ALL_MODEL_NAMES = WORD_LEVEL_MODELS | HUGGINGFACE_MODELS


def build_model(
    config: ConfigDict,
    vocab_size: Optional[int] = None,
    tokenizer=None,
    pretrained_embeddings: Optional[torch.Tensor] = None,
):
    name = config.model.name
    if name not in ALL_MODEL_NAMES:
        raise ValueError(f"Unknown model.name '{name}'. Expected one of {sorted(ALL_MODEL_NAMES)}")

    if name in WORD_LEVEL_MODELS:
        assert vocab_size is not None, f"'{name}' is a word-level model and requires vocab_size"

    m = config.model
    freeze_embeddings = m.embedding.get("freeze", False) if "embedding" in m else False

    if name == "cnn_lstm":
        from src.models.cnn_lstm import CNNLSTMCaptioner

        return CNNLSTMCaptioner(
            vocab_size=vocab_size,
            embed_dim=m.embedding.embed_dim,
            hidden_dim=m.decoder.hidden_dim,
            num_layers=m.decoder.num_layers,
            dropout=m.decoder.dropout,
            backbone=m.encoder.backbone,
            pretrained=m.encoder.pretrained,
            freeze_backbone=m.encoder.freeze_backbone,
            fine_tune_from_layer=m.encoder.fine_tune_from_layer,
            pretrained_embeddings=pretrained_embeddings,
            freeze_embeddings=freeze_embeddings,
        )

    if name == "attention_lstm":
        from src.models.attention_lstm import AttentionLSTMCaptioner

        return AttentionLSTMCaptioner(
            vocab_size=vocab_size,
            embed_dim=m.embedding.embed_dim,
            hidden_dim=m.decoder.hidden_dim,
            attention_dim=m.decoder.attention_dim,
            dropout=m.decoder.dropout,
            backbone=m.encoder.backbone,
            pretrained=m.encoder.pretrained,
            freeze_backbone=m.encoder.freeze_backbone,
            fine_tune_from_layer=m.encoder.fine_tune_from_layer,
            spatial_size=m.encoder.spatial_size,
            pretrained_embeddings=pretrained_embeddings,
            freeze_embeddings=freeze_embeddings,
        )

    if name == "transformer_captioner":
        from src.models.transformer_captioner import TransformerCaptioner

        return TransformerCaptioner(
            vocab_size=vocab_size,
            hidden_dim=m.decoder.hidden_dim,
            num_layers=m.decoder.num_layers,
            num_heads=m.decoder.num_heads,
            ffn_dim=m.decoder.ffn_dim,
            dropout=m.decoder.dropout,
            max_position_embeddings=m.decoder.max_position_embeddings,
            backbone=m.encoder.backbone,
            pretrained=m.encoder.pretrained,
            freeze_backbone=m.encoder.freeze_backbone,
            pretrained_embeddings=pretrained_embeddings,
            freeze_embeddings=freeze_embeddings,
        )

    if name == "vit_gpt2":
        from src.models.vit_gpt2 import ViTGPT2Captioner

        return ViTGPT2Captioner(
            encoder_pretrained_name=m.encoder.pretrained_name,
            decoder_pretrained_name=m.decoder.pretrained_name,
            freeze_encoder=m.encoder.freeze_backbone,
            freeze_decoder=m.decoder.freeze_backbone,
            tokenizer=tokenizer,
        )

    if name == "clip_gpt2":
        from src.models.clip_gpt2 import CLIPGPT2Captioner

        return CLIPGPT2Captioner(
            clip_pretrained_name=m.encoder.pretrained_name,
            gpt2_pretrained_name=m.decoder.pretrained_name,
            num_prefix_tokens=m.prefix.num_prefix_tokens,
            mapping_type=m.prefix.mapping_type,
            freeze_clip=m.encoder.freeze_backbone,
            freeze_gpt2=m.decoder.freeze_backbone,
            tokenizer=tokenizer,
        )

    if name == "blip":
        from src.models.blip_finetune import BLIPFineTuner

        return BLIPFineTuner(
            pretrained_name=m.pretrained_name,
            freeze_vision_encoder=m.freeze_vision_encoder,
            freeze_text_decoder=m.freeze_text_decoder,
        )

    if name == "blip2":
        from src.models.blip2_qformer import BLIP2QFormerCaptioner

        return BLIP2QFormerCaptioner(
            vision_encoder_name=m.vision_encoder_name,
            language_model_name=m.language_model_name,
            freeze_vision_encoder=m.freeze_vision_encoder,
            freeze_language_model=m.freeze_language_model,
            num_query_tokens=m.qformer.num_query_tokens,
            qformer_hidden_dim=m.qformer.hidden_dim,
            qformer_num_layers=m.qformer.num_layers,
            qformer_num_heads=m.qformer.num_heads,
            cross_attention_freq=m.qformer.cross_attention_freq,
            tokenizer=tokenizer,
        )

    raise AssertionError("unreachable")
