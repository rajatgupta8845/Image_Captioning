# GPU-enabled image for training and serving image_captioning_ai.
# For a CPU-only image (e.g. running just the API/Streamlit demo without a
# GPU), swap the base image for `python:3.10-slim` and drop the `--index-url`
# line in the pip install step below.
FROM pytorch/pytorch:2.2.0-cuda12.1-cudnn8-runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /workspace

# System dependencies: `libgl1`/`libglib2.0-0` for Pillow/OpenCV-style image
# decoding, `default-jre-headless` so the optional SPICE metric (which shells
# out to a bundled Java tool via pycocoevalcap) can run.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        default-jre-headless \
        git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# NLTK resources needed by the METEOR metric.
RUN python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4'); nltk.download('punkt'); nltk.download('punkt_tab')"

EXPOSE 8000 8501

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
