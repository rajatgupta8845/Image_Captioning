"""FastText subword-aware embeddings trained on the caption corpus.

Unlike Word2Vec, FastText composes a word's vector from its character
n-grams, so it can produce a reasonable vector for a word never seen during
training (plurals, typos, rare compounds common in noisy web-scraped
captions such as Conceptual Captions / SBU) by decomposing it into known
subwords.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

import numpy as np

from src.embeddings.vocab import Vocabulary


def train_fasttext(
    tokenized_captions: Iterable[List[str]],
    embed_dim: int = 300,
    window: int = 5,
    min_count: int = 5,
    min_n: int = 3,
    max_n: int = 6,
    epochs: int = 20,
    workers: int = 4,
    seed: int = 42,
):
    """Train a Skip-Gram FastText model with subword n-grams in [min_n, max_n]."""
    from gensim.models import FastText

    sentences = list(tokenized_captions)
    model = FastText(
        sentences=sentences,
        vector_size=embed_dim,
        window=window,
        min_count=min_count,
        min_n=min_n,
        max_n=max_n,
        sg=1,
        workers=workers,
        epochs=epochs,
        seed=seed,
    )
    return model


def build_embedding_matrix_from_fasttext(vocab: Vocabulary, ft_model, embed_dim: int, seed: int = 42):
    """Every vocab word gets a vector: FastText can synthesize one from
    subwords even for words absent from the training corpus, so there is no
    true OOV case here (only a coverage/confidence distinction)."""
    rng = np.random.default_rng(seed)
    matrix = rng.normal(scale=0.1, size=(len(vocab), embed_dim)).astype(np.float32)

    hits = 0
    for word, idx in vocab.word2idx.items():
        try:
            matrix[idx] = ft_model.wv[word]
            hits += 1
        except KeyError:
            continue  # word too short / no usable subwords; keep random init
    matrix[0] = 0.0  # <pad>
    coverage = hits / max(len(vocab), 1)
    return matrix, coverage


def save_fasttext(model, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(path))


def load_fasttext(path: str | Path):
    from gensim.models import FastText

    return FastText.load(str(path))
