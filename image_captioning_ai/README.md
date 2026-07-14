# image_captioning_ai

A research-grade, config-driven image-captioning system: seven model
architectures (CNN-LSTM through BLIP-2/Q-Former), six embedding/tokenization
strategies, five composable loss functions, and a full training →
evaluation → inference → deployment pipeline over MS COCO, Flickr8k,
Flickr30k, Visual Genome, Conceptual Captions, and SBU.

This is not a demo notebook. Every experimental choice — dataset, encoder,
decoder, embedding strategy, loss weights, scheduler — is a config file
field, so architectures can be swapped and compared without touching code.

## 1. Project overview

The system learns from paired `(image, caption)` data and generates fluent,
semantically grounded captions for unseen images at inference time. It is
built around one invariant: every dataset loader normalizes its source into
the same schema, and every model is instantiated from a YAML config through
one factory function (`src/models/build_model`). That lets the rest of the
codebase — training loop, evaluation, inference, API, Streamlit app — stay
architecture-agnostic.

Seven architectures are implemented, from a from-scratch CNN-LSTM baseline
up to a from-scratch BLIP-2-style Q-Former bridge, so the project doubles as
an ablation testbed: swap the encoder, the embedding strategy, or the loss
weighting, and compare BLEU/METEOR/ROUGE-L/CIDEr/SPICE across runs.

**No results are claimed in this README.** Every number reported by the
evaluation pipeline comes from `src/evaluation/evaluate.py` actually running
a trained checkpoint against a test split — nothing here is fabricated or
extrapolated from published papers.

## 2. Supported datasets

| Dataset | Role |
|---|---|
| **MS COCO Captions** | Primary dataset for final supervised training and evaluation (~5 human captions/image). |
| **Flickr8k** | Quick pipeline verification / small-scale debugging only — not the main dataset. |
| **Flickr30k** | Intermediate-scale training and cross-model comparison. |
| **Visual Genome** | Dense region-level captions, object attributes, and relationship-derived captions for scene-graph-aware training. |
| **Conceptual Captions** | Optional large-scale noisy pretraining (loader follows the same unified schema; bring your own TSV → CSV conversion). |
| **SBU Captioned Photos** | Optional weakly supervised large-scale pretraining (same note as above). |

Every loader (`src/datasets/coco_loader.py`, `flickr_loader.py`,
`visual_genome_loader.py`) converts its source into one unified schema:

```
image_path, image_id, caption, dataset_name
```

`src/datasets/preprocessing.py` then validates it (missing/corrupted images,
empty/duplicate captions), assigns `train/val/test` splits **at the image
level** (a single image's captions never leak across splits), and appends a
`split` column. The result is one CSV every `CaptionDataset` reads from.

## 3. Dataset folder structure

```
data/
  raw/
    coco/
      annotations/captions_train2017.json
      annotations/captions_val2017.json
      train2017/*.jpg
      val2017/*.jpg
    flickr8k/
      Images/*.jpg
      captions.txt            # or Flickr8k.token.txt
    flickr30k/
      flickr30k_images/*.jpg
      results.csv
    visual_genome/
      region_descriptions.json
      image_data.json
      attributes.json          # optional
      relationships.json       # optional
      VG_100K/*.jpg
      VG_100K_2/*.jpg
  processed/
    coco_captions.csv          # written by scripts/prepare_coco.py
    flickr8k_captions.csv      # written by scripts/prepare_flickr.py
    flickr30k_captions.csv
    coco_captions.stats.json   # dataset statistics (Stage 1 output)
```

Datasets are not bundled with this repository — download each from its
official source and place it under `data/raw/<dataset>/` following the
layout above before running the `prepare_*` scripts.

## 4. Preprocessing steps

**Stage 1 — dataset preparation** (`scripts/prepare_coco.py`,
`scripts/prepare_flickr.py`, `src/datasets/preprocessing.py`):
load raw annotations → validate (missing/corrupted images, empty/duplicate
captions) → split train/val/test at the image level → compute and print
statistics (image count, caption count, avg/max caption length, vocabulary
size, split counts) → write the unified CSV.

**Stage 2 — caption preprocessing** (`src/datasets/preprocessing.clean_caption`,
applied inside `CaptionDataset`): lowercased + punctuation-stripped for
word-level models (adds `<pad>`, `<start>`, `<end>`, `<unk>` via
`src/embeddings/vocab.py`), or lightly cleaned (whitespace/punctuation
spacing only) for transformer subword tokenizers. Captions are then
numericalized and padded/truncated to `dataset.max_caption_length`.

**Stage 3 — image preprocessing** (`src/datasets/caption_dataset.build_image_transform`
for CNN/timm-ViT models; `src/embeddings/tokenizer_utils.get_image_processor`
for HF vision encoders): resize to the model's expected input size,
normalize with ImageNet statistics (CNN family) or the pretrained
checkpoint's own processor (ViT/CLIP/BLIP/BLIP-2), and apply training-time
augmentation (random resized crop, horizontal flip, color jitter, and
*small-angle-only* random rotation — large rotations can invert spatial
relations like "above"/"below" that a caption describes).

## 5. Model architectures

| # | Name (`model.name`) | Encoder | Decoder | Config |
|---|---|---|---|---|
| 1 | `cnn_lstm` | ResNet50/101, DenseNet121, EfficientNet-B0 | LSTM (image feature seeds h0/c0) | `configs/cnn_lstm.yaml` |
| 2 | `attention_lstm` | Same CNN family, kept spatial | Bahdanau-attention LSTM, doubly-stochastic regularized | `configs/attention_lstm.yaml` |
| 3 | `transformer_captioner` | `timm` ViT/Swin/ConvNeXt | From-scratch causal Transformer decoder | `configs/transformer_captioner.yaml` |
| 4 | `vit_gpt2` | HF ViT | HF GPT-2 (via `VisionEncoderDecoderModel`) | `configs/vit_gpt2.yaml` |
| 5 | `clip_gpt2` | CLIP image encoder | GPT-2 with a projected soft-prompt prefix (ClipCap-style) | `configs/clip_gpt2.yaml` |
| 6 | `blip` | BLIP vision tower | BLIP causal text decoder, fine-tuned | `configs/blip.yaml` |
| 7 | `blip2` | Frozen HF vision encoder | From-scratch Q-Former bridge + causal LM | `configs/blip2.yaml` |

All seven are instantiated through `src.models.build_model(config, ...)`.
Implementation notes worth knowing before relying on models 6/7:

- **`blip`**: `transformers.BlipForConditionalGeneration` ships a vision
  tower + causal text decoder but no separate bidirectional text encoder, so
  ITC/ITM reuse the causal decoder's last-token hidden state as the text
  representation instead of a second text tower. See the docstring in
  `src/models/blip_finetune.py` for the exact tradeoff.
- **`blip2`**: built from scratch (learnable query tokens + self/cross
  attention layers bridging a frozen vision encoder and a causal LM) rather
  than loading a pretrained `Blip2Model` checkpoint, because the official
  BLIP-2 checkpoints bundle one fixed vision/LM pair and are not composable
  with the `vision_encoder_name` / `language_model_name` config knobs this
  project exposes for ablation. See `src/models/blip2_qformer.py`.

## 6. Word embedding options

Configured via `model.embedding.*` in each config file:

1. **Learnable (`learnable`)** — plain `nn.Embedding`, trained jointly with
   the captioning loss. Default for `cnn_lstm` / `transformer_captioner`.
2. **Word2Vec (`word2vec`)** — trained on the caption corpus itself
   (`src/embeddings/word2vec.py`, Skip-Gram with Negative Sampling via
   `gensim`), then used to initialize the decoder embedding table.
3. **GloVe (`glove`)** — loads a pretrained `.txt` vector file
   (`src/embeddings/glove.py`), maps it onto the task vocabulary, and
   randomly initializes any word GloVe never saw.
4. **FastText (`fasttext`)** — subword-aware embeddings trained on the
   caption corpus (`src/embeddings/fasttext.py`); can synthesize a vector
   for words absent from training via character n-grams.
5. **Transformer token embeddings** — GPT-2/BLIP/T5-style subword
   tokenization via `src/embeddings/tokenizer_utils.get_tokenizer`, used by
   `vit_gpt2` / `clip_gpt2` / `blip` / `blip2` instead of a manual
   vocabulary.
6. **CLIP text embeddings** — `src/embeddings/tokenizer_utils.encode_text_clip`
   / `CLIPGPT2Captioner.encode_text_clip`, used for the optional image-text
   contrastive alignment term in `clip_gpt2`.

Every option supports `freeze: true/false` to control whether the loaded
vectors stay fixed or are fine-tuned jointly with the captioning loss.

## 7. Loss functions

| Loss | Module | Used by |
|---|---|---|
| Caption cross-entropy (+ label smoothing) | `src/losses/caption_loss.py` | `cnn_lstm`, `attention_lstm`, `transformer_captioner` |
| Autoregressive LM loss | HF `.loss` / `caption_loss.py` | `vit_gpt2`, `clip_gpt2`, `blip`, `blip2` |
| Image-text contrastive (symmetric InfoNCE) | `src/losses/contrastive_loss.py` | `clip_gpt2` (optional), `blip`, `blip2` |
| Image-text matching (binary, hard-negative mined) | `src/losses/image_text_matching_loss.py` | `blip`, `blip2` |
| Doubly-stochastic attention regularization | `src/losses/attention_regularization.py` | `attention_lstm` (optional, `loss.attention_regularization: true`) |
| Self-critical sequence training (CIDEr reward) | `src/losses/reinforcement_loss.py` | Optional RL fine-tuning stage (`rl_finetune.enabled: true`) |

`src/training/trainer.compute_loss` is the single dispatch point that
combines these per `config.model.name` — see that function for exactly how
component losses are weighted for BLIP/BLIP-2's `L = L_LM + L_ITC + L_ITM`.

## 8. Training commands

```bash
# Stage 1: prepare a dataset into the unified CSV schema
python scripts/prepare_coco.py --root data/raw/coco --output data/processed/coco_captions.csv
python scripts/prepare_flickr.py --dataset flickr8k --root data/raw/flickr8k --output data/processed/flickr8k_captions.csv

# Train any model from its config
python -m src.training.train --config configs/cnn_lstm.yaml
python -m src.training.train --config configs/attention_lstm.yaml
python -m src.training.train --config configs/transformer_captioner.yaml
python -m src.training.train --config configs/vit_gpt2.yaml
python -m src.training.train --config configs/clip_gpt2.yaml
python -m src.training.train --config configs/blip.yaml
python -m src.training.train --config configs/blip2.yaml

# Or use the per-model convenience wrappers
python scripts/train_cnn_lstm.py
python scripts/train_vit_gpt2.py
python scripts/fine_tune_blip.py --config configs/blip2.yaml

# Ablation without editing YAML: dotted-key overrides
python -m src.training.train --config configs/cnn_lstm.yaml \
    --override model.embedding.type=glove --override training.learning_rate=1e-4
```

Training supports mixed precision (`training.mixed_precision`), gradient
clipping (`training.grad_clip_norm`), LR scheduling
(`reduce_on_plateau` / `cosine` with warmup / `step` / `none`, see
`src/training/scheduler.py`), early stopping
(`training.early_stopping_patience`), and checkpointing
(`checkpoint.save_best_metric: val_cider | val_loss`, see
`src/training/checkpointing.py`). Per-epoch train/val loss and metrics are
logged to `logging.log_dir/metrics.csv` (+ TensorBoard if installed), and
`logging.log_dir/samples_epoch_N.json` captures generated captions each
epoch for qualitative tracking.

## 9. Evaluation commands

```bash
python -m src.evaluation.evaluate \
    --config configs/blip.yaml \
    --checkpoint checkpoints/blip/best.pt \
    --output results/blip_test.json
```

Runs every decoding strategy listed in `evaluation.decoding` (greedy, beam
at each size in `evaluation.beam_sizes`, top-k, nucleus) over the test
split and reports BLEU-1..4, METEOR, ROUGE-L, CIDEr, and SPICE
(`src/evaluation/metrics.py`) for each. SPICE requires a local JVM
(`default-jre-headless` in the Docker image); if unavailable, it is reported
as `null` rather than a fabricated value. Compare multiple models with
`notebooks/model_comparison.ipynb`.

Qualitative evaluation (image + ground truth + prediction + beam top-k +
attention overlay where supported):

```python
from src.evaluation.qualitative_eval import qualitative_report
qualitative_report(model, config, image_path, ground_truth_captions, transform,
                    output_path="results/qualitative/sample.png", vocab=vocab, beam_size=5)
```

or open `notebooks/attention_visualization.ipynb`.

## 10. Inference commands

```bash
# Single image
python -m src.inference.predict --config configs/vit_gpt2.yaml \
    --checkpoint checkpoints/vit_gpt2/best.pt --image path/to/image.jpg --decoding beam --beam_size 5

# Batch (directory of images -> JSON or CSV)
python -m src.inference.predict --config configs/blip.yaml \
    --checkpoint checkpoints/blip/best.pt --image_dir data/raw/coco/val2017 \
    --output predictions.csv --decoding nucleus
```

Supports `--decoding {beam, greedy, top_k, nucleus}`. Beam search
implementations live in `src/inference/beam_search.py` (generic across the
LSTM family via a shared `encode` / `init_hidden_state` / `decode_step`
interface, a dedicated path for the from-scratch transformer, and a
thin call-through to HF `.generate()` for `vit_gpt2`/`clip_gpt2`/`blip`/`blip2`);
sampling strategies live in `src/inference/sampling.py`.

## 11. Streamlit usage

```bash
streamlit run src/app/streamlit_app.py
```

Upload an image, pick a model from the dropdown (auto-populated from
`configs/*.yaml`, filtered to those with a `checkpoints/<name>/best.pt`
present), and view the generated caption, top-k beam candidates, matching
ground-truth captions (if the uploaded filename matches a row in
`data/processed/*.csv`), and an attention-map overlay for `attention_lstm`.

## 12. FastAPI usage

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

```bash
curl -X POST "http://localhost:8000/caption?decoding=beam&beam_size=5" \
    -F "file=@path/to/image.jpg"
```

Returns `{"caption": ..., "confidence": ..., "model_name": ..., "inference_time_ms": ...}`.
`confidence` is the length-normalized beam log-probability where available
(word-level beam search) and `null` for decoding paths without a comparable
per-sequence score. The served model is selected via the
`CAPTIONING_MODEL_CONFIG` / `CAPTIONING_MODEL_CHECKPOINT` environment
variables (see `docker-compose.yml`). `GET /health` and `GET /models` are
also available.

## 13. Docker deployment

```bash
docker compose up --build
```

Starts the FastAPI backend on `:8000` and the Streamlit app on `:8501`,
both built from the same `Dockerfile` (based on
`pytorch/pytorch:2.2.0-cuda12.1-cudnn8-runtime`). GPU access requires the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/)
on the host; on a CPU-only host, remove the `deploy.resources.reservations.devices`
block from the `api` service in `docker-compose.yml`. `data/`, `checkpoints/`,
`logs/`, and `results/` are bind-mounted so trained checkpoints and datasets
persist outside the container.

## 14. Expected limitations

- **No pretrained results are bundled.** Every metric this project reports
  comes from actually training and evaluating a checkpoint in your
  environment — there is no shortcut to "good" numbers without GPU time and
  the actual datasets.
- The from-scratch transformer decoders (`transformer_captioner`, and the
  beam search for it) recompute the full decoder forward pass at every
  generation step (no KV cache), which is O(T²) in caption length — fine at
  this project's target caption lengths (~40 tokens) but not production-grade
  decoding speed.
- `blip`'s ITC/ITM losses reuse BLIP's causal text decoder as a pooled text
  tower instead of a second bidirectional text encoder (see §5); this
  preserves the three-loss *objective* but is not a literal reproduction of
  the original BLIP architecture.
- `blip2` is a from-scratch, architecturally-faithful Q-Former bridge, not
  the official pretrained BLIP-2 checkpoint — it will need real pretraining
  compute to reach anything comparable to published BLIP-2 numbers.
- SPICE requires a local Java runtime; in environments without one, SPICE is
  reported as `null` rather than silently omitted or faked.
- Visual Genome region descriptions are short and localized, not full-scene
  narratives — mixing them into whole-image caption training without
  care can bias a model toward terse, fragment-like captions.
- Conceptual Captions / SBU loaders are not included as dedicated modules;
  they follow the same unified `(image_path, image_id, caption,
  dataset_name)` schema as the other loaders, so wiring one in is a matter
  of writing a TSV/URL-list → DataFrame conversion, not a schema change.

## 15. Future improvements

- KV-caching for the from-scratch transformer decoder (`transformer_captioner`)
  to make beam search sub-quadratic.
- A true bidirectional text encoder for `blip`'s ITC/ITM losses, matching
  the original paper's dual-encoder design exactly.
- LoRA / adapter-based partial fine-tuning for the large HF backbones
  (`vit_gpt2`, `clip_gpt2`, `blip`, `blip2`) to reduce fine-tuning memory
  footprint.
- Conceptual Captions / SBU loaders as first-class modules alongside
  `coco_loader.py` / `flickr_loader.py` / `visual_genome_loader.py`.
- Wiring the self-critical RL fine-tuning stage (`src/losses/reinforcement_loss.py`)
  into `Trainer` as a second training phase controlled by `rl_finetune.enabled`.
- Scene-graph-conditioned decoding that consumes Visual Genome's
  relationship/attribute annotations directly, rather than only as flattened
  synthetic captions.
