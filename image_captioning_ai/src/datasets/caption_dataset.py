"""Unified PyTorch Dataset over the (image_path, image_id, caption, dataset_name,
split) schema produced by `preprocessing.py` + the per-source loaders.

Two dataset classes are exposed:

- `CaptionDataset`: one sample per (image, caption) pair. Used for training,
  where iterating over every caption of every image is the desired behavior
  (an image with 5 captions contributes 5 training examples per epoch).
- `CaptionEvalDataset`: one sample per unique image, carrying *all* of its
  reference captions. Used for validation/test, since BLEU/METEOR/ROUGE-L/
  CIDEr/SPICE all score a hypothesis against the full reference set.

Both classes work in two tokenization modes:
- "word_level": manual `Vocabulary` (see `embeddings/vocab.py`), used by
  CNN-LSTM / attention-LSTM / the from-scratch transformer captioner.
- "huggingface": a HF `PreTrainedTokenizer` (GPT-2/BERT/BLIP/T5 style
  subword tokenization), used by ViT-GPT2 / CLIP-GPT2 / BLIP / BLIP-2.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, List, Optional, Sequence

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from src.datasets.preprocessing import clean_caption
from src.embeddings.vocab import Vocabulary

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_image_transform(
    image_size: int,
    split: str,
    augmentation: Optional[dict] = None,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> Callable:
    """Build a torchvision transform for CNN/ViT-from-timm style encoders.

    HuggingFace-hosted vision encoders (CLIP/BLIP/BLIP-2/ViT-from-HF) should
    instead use `embeddings.tokenizer_utils.get_image_processor`, which
    applies the exact normalization the pretrained checkpoint expects.
    """
    augmentation = augmentation or {}
    ops: List[Callable] = []

    if split == "train":
        if augmentation.get("random_resized_crop", True):
            ops.append(transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)))
        else:
            ops.append(transforms.Resize((image_size, image_size)))
        if augmentation.get("horizontal_flip", True):
            ops.append(transforms.RandomHorizontalFlip(p=0.5))
        if augmentation.get("color_jitter", False):
            ops.append(transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2))
        rotation_degrees = augmentation.get("random_rotation_degrees", 0)
        if rotation_degrees:
            # Small rotations only -- large rotations can invert spatial relations
            # ("above"/"below") that a caption describes, corrupting the label.
            ops.append(transforms.RandomRotation(degrees=rotation_degrees))
    else:
        ops.append(transforms.Resize((image_size, image_size)))

    ops += [transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)]
    return transforms.Compose(ops)


def _load_image(path: str) -> Image.Image:
    with Image.open(path) as img:
        return img.convert("RGB")


class CaptionDataset(Dataset):
    """One (image, caption) pair per sample -- used for training."""

    def __init__(
        self,
        csv_path: str | Path,
        split: str,
        image_transform: Callable,
        tokenizer_mode: str = "word_level",
        vocab: Optional[Vocabulary] = None,
        hf_tokenizer=None,
        max_caption_length: int = 40,
        dataset_names: Optional[Sequence[str]] = None,
    ) -> None:
        assert tokenizer_mode in ("word_level", "huggingface")
        if tokenizer_mode == "word_level":
            assert vocab is not None, "word_level mode requires a fitted Vocabulary"
        else:
            assert hf_tokenizer is not None, "huggingface mode requires a tokenizer"

        df = pd.read_csv(csv_path)
        df = df[df["split"] == split]
        if dataset_names:
            df = df[df["dataset_name"].isin(dataset_names)]
        self.df = df.reset_index(drop=True)

        self.image_transform = image_transform
        self.tokenizer_mode = tokenizer_mode
        self.vocab = vocab
        self.hf_tokenizer = hf_tokenizer
        self.max_caption_length = max_caption_length

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        image = self.image_transform(_load_image(row["image_path"]))

        if self.tokenizer_mode == "word_level":
            cleaned = clean_caption(str(row["caption"]), mode="word_level")
            caption_ids = torch.tensor(
                self.vocab.numericalize(cleaned, self.max_caption_length), dtype=torch.long
            )
            return {
                "image": image,
                "caption_ids": caption_ids,
                "caption_text": cleaned,
                "image_id": row["image_id"],
            }

        cleaned = clean_caption(str(row["caption"]), mode="transformer")
        encoded = self.hf_tokenizer(
            cleaned,
            max_length=self.max_caption_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "image": image,
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "caption_text": cleaned,
            "image_id": row["image_id"],
        }


class CaptionEvalDataset(Dataset):
    """One unique image per sample, carrying every reference caption -- used
    for validation/test so evaluation metrics see the full reference set."""

    def __init__(
        self,
        csv_path: str | Path,
        split: str,
        image_transform: Callable,
        dataset_names: Optional[Sequence[str]] = None,
        clean_mode: str = "word_level",
    ) -> None:
        df = pd.read_csv(csv_path)
        df = df[df["split"] == split]
        if dataset_names:
            df = df[df["dataset_name"].isin(dataset_names)]

        self.clean_mode = clean_mode
        grouped = (
            df.groupby(["image_id", "image_path"])["caption"]
            .apply(list)
            .reset_index()
            .rename(columns={"caption": "references"})
        )
        self.df = grouped.reset_index(drop=True)
        self.image_transform = image_transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        image = self.image_transform(_load_image(row["image_path"]))
        references = [clean_caption(str(c), mode=self.clean_mode) for c in row["references"]]
        return {
            "image": image,
            "image_id": row["image_id"],
            "image_path": row["image_path"],
            "references": references,
        }


def word_level_collate_fn(batch: List[dict]) -> dict:
    return {
        "image": torch.stack([b["image"] for b in batch]),
        "caption_ids": torch.stack([b["caption_ids"] for b in batch]),
        "caption_text": [b["caption_text"] for b in batch],
        "image_id": [b["image_id"] for b in batch],
    }


def huggingface_collate_fn(batch: List[dict]) -> dict:
    return {
        "image": torch.stack([b["image"] for b in batch]),
        "input_ids": torch.stack([b["input_ids"] for b in batch]),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
        "caption_text": [b["caption_text"] for b in batch],
        "image_id": [b["image_id"] for b in batch],
    }


def eval_collate_fn(batch: List[dict]) -> dict:
    return {
        "image": torch.stack([b["image"] for b in batch]),
        "image_id": [b["image_id"] for b in batch],
        "image_path": [b["image_path"] for b in batch],
        "references": [b["references"] for b in batch],
    }
