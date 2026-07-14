"""Qualitative evaluation: for a single image, render the image alongside its
ground-truth captions, the generated caption, the beam-search top-k
alternatives, and (for `attention_lstm`) a per-word attention-map overlay.

Used both interactively (notebooks) and as a batch report generator
(`evaluate_qualitative_batch`), saving one PNG per image under
`output_dir` so results can be reviewed without a live Python session.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from src.inference.beam_search import beam_search_hf, beam_search_lstm, beam_search_transformer_scratch
from src.models import HUGGINGFACE_MODELS, WORD_LEVEL_MODELS


def render_attention_overlay(image: Image.Image, alphas: torch.Tensor, words: List[str], output_path: str) -> None:
    """`alphas`: [T, L] where L is a perfect square (spatial_size^2) region grid."""
    spatial_size = int(np.sqrt(alphas.shape[1]))
    num_words = min(len(words), alphas.shape[0])

    cols = min(5, max(num_words, 1))
    rows = (num_words + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
    axes = np.atleast_1d(axes).flatten()

    for i in range(num_words):
        ax = axes[i]
        ax.imshow(image)
        attn_map = alphas[i].reshape(spatial_size, spatial_size).numpy()
        attn_map = np.array(Image.fromarray(attn_map).resize(image.size, resample=Image.BILINEAR))
        ax.imshow(attn_map, alpha=0.6, cmap="jet")
        ax.set_title(words[i], fontsize=10)
        ax.axis("off")

    for i in range(num_words, len(axes)):
        axes[i].axis("off")

    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120)
    plt.close(fig)


def qualitative_report(
    model,
    config,
    image_path: str,
    ground_truth_captions: List[str],
    image_transform,
    output_path: str,
    vocab=None,
    tokenizer=None,
    beam_size: int = 5,
    device: str = "cpu",
) -> dict:
    """Generate a single-image qualitative report: figure with the image,
    ground-truth captions, and top-k beam-search hypotheses; attention
    overlay is rendered as a companion figure when the model supports it.
    Returns a dict summary (also useful for API/Streamlit responses)."""
    model.eval()
    name = config.model.name
    max_len = config.dataset.max_caption_length

    pil_image = Image.open(image_path).convert("RGB")
    image_tensor = image_transform(pil_image).unsqueeze(0).to(device)

    attention_alphas: Optional[torch.Tensor] = None
    top_k_captions: List[str] = []

    if name in WORD_LEVEL_MODELS:
        if name == "transformer_captioner":
            beams = beam_search_transformer_scratch(model, image_tensor, beam_size, max_len)
        else:
            beams = beam_search_lstm(model, image_tensor, beam_size, max_len)
        top_k_captions = [vocab.decode(b["token_ids"]) for b in beams]
        best_caption = top_k_captions[0] if top_k_captions else ""
        if beams and beams[0]["alphas"] is not None:
            attention_alphas = beams[0]["alphas"]
    else:
        generated = beam_search_hf(model, image_tensor, num_beams=beam_size, max_length=max_len)
        best_caption = tokenizer.decode(generated[0], skip_special_tokens=True).strip()
        top_k_captions = [best_caption]

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(pil_image)
    ax.axis("off")
    gt_text = "\n".join(f"GT: {c}" for c in ground_truth_captions[:5])
    ax.set_title(f"Predicted: {best_caption}\n\n{gt_text}", fontsize=9, loc="left")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)

    result = {
        "image_path": image_path,
        "prediction": best_caption,
        "top_k_predictions": top_k_captions,
        "ground_truth_captions": ground_truth_captions,
        "figure_path": output_path,
    }

    if attention_alphas is not None:
        words = best_caption.split()
        attn_path = str(Path(output_path).with_suffix("")) + "_attention.png"
        render_attention_overlay(pil_image, attention_alphas, words, attn_path)
        result["attention_figure_path"] = attn_path

    return result
