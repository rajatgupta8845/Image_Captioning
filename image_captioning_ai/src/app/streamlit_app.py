"""Streamlit frontend for interactive captioning.

    streamlit run src/app/streamlit_app.py

Upload an image, pick a model config/checkpoint pair from the dropdown
(populated from `configs/*.yaml`), and view the generated caption alongside
ground-truth captions (if the image path matches a row in the processed
CSV) and an attention-map overlay (for `attention_lstm`). Models are cached
per session so switching back to a previously used model does not reload it.
"""
from __future__ import annotations

import glob
import os
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from src.evaluation.qualitative_eval import render_attention_overlay
from src.inference.beam_search import beam_search_hf, beam_search_lstm, beam_search_transformer_scratch
from src.inference.predict import load_model_for_inference
from src.models import WORD_LEVEL_MODELS

st.set_page_config(page_title="image_captioning_ai", layout="wide")


def discover_configs() -> dict:
    configs = {}
    for path in sorted(glob.glob("configs/*.yaml")):
        name = Path(path).stem
        checkpoint = f"checkpoints/{name}/best.pt"
        configs[name] = {"config_path": path, "checkpoint_path": checkpoint, "available": os.path.exists(checkpoint)}
    return configs


@st.cache_resource(show_spinner="Loading model...")
def get_model(config_path: str, checkpoint_path: str):
    return load_model_for_inference(config_path, checkpoint_path)


def find_ground_truth(image_path: str) -> list:
    for csv_path in glob.glob("data/processed/*.csv"):
        try:
            df = pd.read_csv(csv_path)
        except Exception:
            continue
        matches = df[df["image_path"].apply(lambda p: Path(str(p)).name) == Path(image_path).name]
        if len(matches):
            return matches["caption"].tolist()
    return []


def main() -> None:
    st.title("image_captioning_ai")
    st.caption("Research-grade image captioning: upload an image and compare architectures.")

    configs = discover_configs()
    available = {k: v for k, v in configs.items() if v["available"]}

    col_left, col_right = st.columns([1, 1])

    with col_left:
        if not available:
            st.warning(
                "No trained checkpoints found under `checkpoints/<model>/best.pt`. "
                "Train a model first (see README), then refresh this page."
            )
            model_name = st.selectbox("Model", list(configs.keys()), disabled=True)
        else:
            model_name = st.selectbox("Model", list(available.keys()))

        beam_size = st.slider("Beam size", min_value=1, max_value=10, value=5)
        uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp", "webp"])

    if uploaded_file is None:
        st.info("Upload an image to generate a caption.")
        return

    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp:
        tmp.write(uploaded_file.getbuffer())
        tmp_path = tmp.name

    image = Image.open(tmp_path).convert("RGB")
    with col_left:
        st.image(image, caption="Uploaded image", use_column_width=True)

    if not available:
        return

    model, config, vocab, tokenizer, transform, device = get_model(
        configs[model_name]["config_path"], configs[model_name]["checkpoint_path"]
    )

    image_tensor = transform(image).unsqueeze(0).to(device)
    max_len = config.dataset.max_caption_length

    with col_right:
        st.subheader("Generated caption")
        with st.spinner("Generating..."):
            attention_alphas = None
            if config.model.name in WORD_LEVEL_MODELS:
                if config.model.name == "transformer_captioner":
                    beams = beam_search_transformer_scratch(model, image_tensor, beam_size, max_len)
                else:
                    beams = beam_search_lstm(model, image_tensor, beam_size, max_len)
                top_k = [vocab.decode(b["token_ids"]) for b in beams]
                if beams and beams[0]["alphas"] is not None:
                    attention_alphas = beams[0]["alphas"]
            else:
                generated = beam_search_hf(model, image_tensor, num_beams=beam_size, max_length=max_len)
                top_k = [tokenizer.decode(generated[0], skip_special_tokens=True).strip()]

        best_caption = top_k[0] if top_k else ""
        st.success(best_caption)

        if len(top_k) > 1:
            with st.expander("Top-k beam search captions"):
                for i, cap in enumerate(top_k, start=1):
                    st.write(f"{i}. {cap}")

        ground_truths = find_ground_truth(uploaded_file.name)
        if ground_truths:
            with st.expander("Ground-truth captions"):
                for gt in ground_truths:
                    st.write(f"- {gt}")

        if attention_alphas is not None:
            st.subheader("Attention map")
            attn_path = tempfile.mktemp(suffix=".png")
            render_attention_overlay(image, attention_alphas, best_caption.split(), attn_path)
            st.image(attn_path, use_column_width=True)

    os.remove(tmp_path)


if __name__ == "__main__":
    main()
