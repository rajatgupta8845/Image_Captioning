"""Tests for the unified dataset schema: cleaning, validation, splitting,
statistics, and the `CaptionDataset` / `CaptionEvalDataset` PyTorch datasets."""
from __future__ import annotations

import pandas as pd
import pytest
import torch
from PIL import Image

from src.datasets.caption_dataset import (
    CaptionDataset,
    CaptionEvalDataset,
    build_image_transform,
    eval_collate_fn,
    word_level_collate_fn,
)
from src.datasets.preprocessing import clean_caption, compute_statistics, create_splits, validate_dataset
from src.embeddings.vocab import Vocabulary


@pytest.fixture
def tiny_images(tmp_path):
    paths = []
    for i in range(4):
        path = tmp_path / f"img_{i}.jpg"
        Image.new("RGB", (32, 32), color=(i * 10, 100, 100)).save(path)
        paths.append(str(path))
    return paths


@pytest.fixture
def unified_df(tiny_images):
    rows = []
    for i, path in enumerate(tiny_images):
        for j in range(2):
            rows.append({"image_path": path, "image_id": f"img_{i}", "caption": f"A photo of thing {i} number {j} !!", "dataset_name": "synthetic"})
    return pd.DataFrame(rows)


def test_clean_caption_word_level_strips_punctuation():
    cleaned = clean_caption("A Dog Runs, Fast!! (really)", mode="word_level")
    assert cleaned == "a dog runs fast really"


def test_clean_caption_transformer_preserves_punctuation():
    cleaned = clean_caption("A dog runs , fast !", mode="transformer")
    assert cleaned == "A dog runs, fast!"


def test_validate_dataset_flags_empty_and_duplicate_captions(unified_df):
    df = pd.concat([unified_df, pd.DataFrame([{"image_path": unified_df.iloc[0]["image_path"], "image_id": "img_0", "caption": "", "dataset_name": "synthetic"}])], ignore_index=True)
    result = validate_dataset(df, check_images=False)
    assert "empty_caption" in result["rejected"]["reject_reason"].values
    assert len(result["clean"]) == len(unified_df)


def test_validate_dataset_flags_missing_images(unified_df):
    df = unified_df.copy()
    df.loc[0, "image_path"] = "/nonexistent/path.jpg"
    result = validate_dataset(df, check_images=True)
    assert "missing_or_corrupted_image" in result["rejected"]["reject_reason"].values


def test_create_splits_never_leaks_image_across_splits(unified_df):
    split_df = create_splits(unified_df, train_split=0.5, val_split=0.25, test_split=0.25, seed=0)
    per_image_splits = split_df.groupby("image_id")["split"].nunique()
    assert (per_image_splits == 1).all()


def test_compute_statistics_reports_expected_fields(unified_df):
    stats = compute_statistics(unified_df)
    assert stats["num_images"] == 4
    assert stats["num_captions"] == 8
    assert stats["vocab_size"] > 0
    assert stats["datasets_included"] == ["synthetic"]


def test_caption_dataset_word_level_roundtrip(tmp_path, unified_df):
    split_df = create_splits(unified_df, 0.5, 0.25, 0.25, seed=0)
    csv_path = tmp_path / "captions.csv"
    split_df.to_csv(csv_path, index=False)

    vocab = Vocabulary.build_from_captions([clean_caption(c, "word_level") for c in split_df["caption"]], min_freq=1)
    transform = build_image_transform(image_size=32, split="train")

    train_split_name = split_df["split"].mode()[0]
    dataset = CaptionDataset(csv_path, train_split_name, transform, "word_level", vocab, max_caption_length=10)
    assert len(dataset) > 0

    sample = dataset[0]
    assert sample["image"].shape == (3, 32, 32)
    assert sample["caption_ids"].shape == (10,)

    batch = word_level_collate_fn([dataset[i] for i in range(min(2, len(dataset)))])
    assert isinstance(batch["image"], torch.Tensor)


def test_caption_eval_dataset_groups_all_references(tmp_path, unified_df):
    split_df = create_splits(unified_df, 1.0, 0.0, 0.0, seed=0)
    csv_path = tmp_path / "captions.csv"
    split_df.to_csv(csv_path, index=False)

    transform = build_image_transform(image_size=32, split="val")
    dataset = CaptionEvalDataset(csv_path, "train", transform)
    assert len(dataset) == 4  # 4 unique images
    sample = dataset[0]
    assert len(sample["references"]) == 2  # 2 captions per image

    batch = eval_collate_fn([dataset[i] for i in range(len(dataset))])
    assert len(batch["references"]) == 4
