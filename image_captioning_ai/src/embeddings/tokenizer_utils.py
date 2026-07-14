"""HuggingFace tokenizer / image-processor helpers for transformer-based
captioners (ViT-GPT2, CLIP-GPT2, BLIP, BLIP-2).

These models use subword tokenization instead of the manual `Vocabulary`
class, so no vocabulary-building step is needed -- the pretrained tokenizer
already defines the token space the language-model head was trained against.
"""
from __future__ import annotations

from typing import Callable

import torch

_TOKENIZER_ALIASES = {
    "gpt2": "gpt2",
    "bert": "bert-base-uncased",
    "blip": "Salesforce/blip-image-captioning-base",
    "blip2": "gpt2",
    "t5": "t5-base",
    "clip": "openai/clip-vit-base-patch32",
}


def get_tokenizer(name_or_alias: str):
    """Load a HF tokenizer by alias (see `_TOKENIZER_ALIASES`) or full model id.

    GPT-2-family tokenizers ship without a pad token; we reuse EOS as PAD
    (standard practice for causal-LM captioning) so batched generation and
    loss masking behave correctly.
    """
    from transformers import AutoTokenizer

    model_id = _TOKENIZER_ALIASES.get(name_or_alias, name_or_alias)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def get_image_processor(pretrained_name: str) -> Callable:
    """Return a callable `PIL.Image -> torch.FloatTensor[C,H,W]` that applies
    the exact resize/normalize statistics the given pretrained vision
    checkpoint expects (ViT / CLIP / BLIP each differ)."""
    from transformers import AutoImageProcessor

    processor = AutoImageProcessor.from_pretrained(pretrained_name)

    def _transform(image):
        return processor(images=image, return_tensors="pt")["pixel_values"].squeeze(0)

    return _transform


@torch.no_grad()
def encode_text_clip(captions, clip_model, clip_tokenizer, device: str = "cpu") -> torch.Tensor:
    """Encode captions into CLIP's shared image-text embedding space.

    Used for CLIP-style contrastive pretraining / retrieval-based captioning
    (embedding option 6 in the project spec). Returns L2-normalized text
    embeddings of shape [B, projection_dim].
    """
    inputs = clip_tokenizer(captions, padding=True, truncation=True, return_tensors="pt").to(device)
    text_features = clip_model.get_text_features(**inputs)
    return text_features / text_features.norm(dim=-1, keepdim=True)
