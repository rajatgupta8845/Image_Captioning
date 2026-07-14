"""Generic training entry point: `python -m src.training.train --config configs/<name>.yaml`.

Ties together every stage in the training spec for a single model, chosen
entirely by the config file: dataset loading -> vocabulary/tokenizer setup ->
embedding initialization -> model construction -> `Trainer.fit()`. The
per-model convenience scripts under `scripts/` (`train_cnn_lstm.py`,
`train_vit_gpt2.py`, ...) are thin wrappers that just call `main()` with a
fixed `--config` default, so there is exactly one training implementation.
"""
from __future__ import annotations

import argparse
from typing import Optional, Tuple

import torch
from torch.utils.data import DataLoader

from src.datasets.caption_dataset import (
    CaptionDataset,
    CaptionEvalDataset,
    build_image_transform,
    eval_collate_fn,
    huggingface_collate_fn,
    word_level_collate_fn,
)
from src.datasets.preprocessing import clean_caption
from src.embeddings.vocab import Vocabulary
from src.models import HUGGINGFACE_MODELS, WORD_LEVEL_MODELS, build_model
from src.training.trainer import Trainer
from src.utils.common import set_seed
from src.utils.config import load_config


def build_vocabulary(config, csv_path: str) -> Vocabulary:
    import pandas as pd

    df = pd.read_csv(csv_path)
    train_captions = df[df["split"] == "train"]["caption"].astype(str)
    cleaned = train_captions.apply(lambda c: clean_caption(c, mode="word_level"))
    return Vocabulary.build_from_captions(cleaned.tolist(), min_freq=config.dataset.get("min_word_freq", 5))


def build_pretrained_embedding_matrix(config, vocab: Vocabulary, csv_path: str) -> Optional[torch.Tensor]:
    embedding_type = config.model.embedding.type
    embed_dim = config.model.embedding.embed_dim

    if embedding_type == "learnable":
        return None

    import pandas as pd

    df = pd.read_csv(csv_path)
    train_captions = df[df["split"] == "train"]["caption"].astype(str)
    tokenized = [clean_caption(c, mode="word_level").split() for c in train_captions]

    if embedding_type == "word2vec":
        from src.embeddings.word2vec import build_embedding_matrix_from_word2vec, train_word2vec

        w2v_model = train_word2vec(tokenized, embed_dim=embed_dim)
        matrix, coverage = build_embedding_matrix_from_word2vec(vocab, w2v_model, embed_dim)
    elif embedding_type == "glove":
        from src.embeddings.glove import build_embedding_matrix_from_glove, load_glove_vectors

        glove_vectors = load_glove_vectors(config.model.embedding.pretrained_path, embed_dim)
        matrix, coverage = build_embedding_matrix_from_glove(vocab, glove_vectors, embed_dim)
    elif embedding_type == "fasttext":
        from src.embeddings.fasttext import build_embedding_matrix_from_fasttext, train_fasttext

        ft_model = train_fasttext(tokenized, embed_dim=embed_dim)
        matrix, coverage = build_embedding_matrix_from_fasttext(vocab, ft_model, embed_dim)
    else:
        raise ValueError(f"Unsupported embedding type '{embedding_type}'")

    print(f"[embeddings] {embedding_type}: vocabulary coverage = {coverage:.2%}")
    return torch.from_numpy(matrix)


def build_transforms(config) -> Tuple[callable, callable]:
    """Returns (train_transform, eval_transform). HF-hosted vision encoders
    use the exact processor for their pretrained checkpoint; from-scratch /
    timm-backed models use ImageNet-normalized torchvision transforms."""
    name = config.model.name
    if name in HUGGINGFACE_MODELS:
        from src.embeddings.tokenizer_utils import get_image_processor

        if name == "vit_gpt2":
            processor_name = config.model.encoder.pretrained_name
        elif name == "clip_gpt2":
            processor_name = config.model.encoder.pretrained_name
        elif name == "blip":
            processor_name = config.model.pretrained_name
        else:  # blip2
            processor_name = config.model.vision_encoder_name
        transform = get_image_processor(processor_name)
        return transform, transform

    image_size = config.dataset.image_size
    train_transform = build_image_transform(image_size, "train", config.get("augmentation"))
    eval_transform = build_image_transform(image_size, "val", config.get("augmentation"))
    return train_transform, eval_transform


def main(config_path: str, overrides: Optional[list] = None) -> None:
    config = load_config(config_path, overrides=overrides)
    set_seed(config.get("seed", 42))

    csv_path = config.dataset.processed_csv
    dataset_names = [config.dataset.name] if config.dataset.name != "all" else None
    is_word_level = config.model.name in WORD_LEVEL_MODELS

    vocab, tokenizer, pretrained_embeddings = None, None, None
    if is_word_level:
        vocab = build_vocabulary(config, csv_path)
        vocab.save(f"{config.checkpoint.dir}/vocab.json")
        pretrained_embeddings = build_pretrained_embedding_matrix(config, vocab, csv_path)
    else:
        from src.embeddings.tokenizer_utils import get_tokenizer

        tokenizer = get_tokenizer(config.dataset.tokenizer)

    train_transform, eval_transform = build_transforms(config)
    max_len = config.dataset.max_caption_length
    tokenizer_mode = "word_level" if is_word_level else "huggingface"

    train_dataset = CaptionDataset(
        csv_path, "train", train_transform, tokenizer_mode, vocab, tokenizer, max_len, dataset_names
    )
    val_loss_dataset = CaptionDataset(
        csv_path, "val", eval_transform, tokenizer_mode, vocab, tokenizer, max_len, dataset_names
    )
    val_eval_dataset = CaptionEvalDataset(
        csv_path, "val", eval_transform, dataset_names, clean_mode="word_level" if is_word_level else "transformer"
    )

    collate_fn = word_level_collate_fn if is_word_level else huggingface_collate_fn
    num_workers = config.training.get("num_workers", 4)
    batch_size = config.training.batch_size

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, collate_fn=collate_fn, drop_last=True)
    val_loss_loader = DataLoader(val_loss_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_fn)
    val_eval_loader = DataLoader(val_eval_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=eval_collate_fn)

    model = build_model(
        config,
        vocab_size=len(vocab) if vocab is not None else None,
        tokenizer=tokenizer,
        pretrained_embeddings=pretrained_embeddings,
    )

    trainer = Trainer(model, config, train_loader, val_loss_loader, val_eval_loader, vocab=vocab, tokenizer=tokenizer)
    trainer.fit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train an image-captioning model from a config file.")
    parser.add_argument("--config", required=True, help="Path to a YAML config under configs/")
    parser.add_argument("--override", action="append", default=[], help="key.subkey=value overrides, repeatable")
    args = parser.parse_args()
    main(args.config, args.override)
