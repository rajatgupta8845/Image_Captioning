"""FastAPI deployment backend.

    POST /caption  (multipart image upload) -> generated caption + metadata
    GET  /health   -> liveness check
    GET  /models   -> which model configs are currently loadable

The model to serve is selected via the `CAPTIONING_MODEL_CONFIG` /
`CAPTIONING_MODEL_CHECKPOINT` environment variables (see `docker-compose.yml`),
defaulting to the ViT-GPT2 checkpoint. The model is loaded once at process
startup, not per-request.
"""
from __future__ import annotations

import io
import os
import tempfile
import time
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from pydantic import BaseModel

from src.inference.predict import load_model_for_inference, predict_image

app = FastAPI(title="image_captioning_ai API", version="1.0.0")

DEFAULT_CONFIG = os.environ.get("CAPTIONING_MODEL_CONFIG", "configs/vit_gpt2.yaml")
DEFAULT_CHECKPOINT = os.environ.get("CAPTIONING_MODEL_CHECKPOINT", "checkpoints/vit_gpt2/best.pt")

_state = {"model": None, "config": None, "vocab": None, "tokenizer": None, "transform": None, "device": None}


class CaptionResponse(BaseModel):
    caption: str
    confidence: Optional[float]
    model_name: str
    inference_time_ms: float


@app.on_event("startup")
def _load_model() -> None:
    if not os.path.exists(DEFAULT_CHECKPOINT):
        # Defer the hard failure to request time with a clear message, rather
        # than crashing the whole API process if the checkpoint just hasn't
        # been trained/downloaded yet in this environment.
        return
    model, config, vocab, tokenizer, transform, device = load_model_for_inference(DEFAULT_CONFIG, DEFAULT_CHECKPOINT)
    _state.update(model=model, config=config, vocab=vocab, tokenizer=tokenizer, transform=transform, device=device)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": _state["model"] is not None}


@app.get("/models")
def models() -> dict:
    return {"active_config": DEFAULT_CONFIG, "active_checkpoint": DEFAULT_CHECKPOINT, "loaded": _state["model"] is not None}


@app.post("/caption", response_model=CaptionResponse)
async def caption(file: UploadFile = File(...), decoding: str = "beam", beam_size: int = 5) -> CaptionResponse:
    if _state["model"] is None:
        raise HTTPException(status_code=503, detail=f"No model loaded. Expected checkpoint at {DEFAULT_CHECKPOINT}")

    contents = await file.read()
    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    tmp_path = os.path.join(tempfile.gettempdir(), f"_captioning_upload_{time.time_ns()}.jpg")
    image.save(tmp_path)
    try:
        caption_text, confidence, inference_time = predict_image(
            _state["model"], _state["config"], tmp_path, _state["transform"],
            _state["vocab"], _state["tokenizer"], _state["device"], decoding, beam_size,
        )
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    return CaptionResponse(
        caption=caption_text,
        confidence=confidence,
        model_name=_state["config"].model.name,
        inference_time_ms=inference_time * 1000,
    )
