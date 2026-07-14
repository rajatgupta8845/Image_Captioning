"""Word2Vec (Skip-Gram with Negative Sampling) trained on the caption corpus.

Trained purely on in-domain caption text (rather than a generic large corpus)
so the resulting vectors capture captioning-specific word usage, then used to
initialize the decoder's `nn.Embedding` table. Embeddings can be frozen or
left trainable (fine-tuned jointly with the captioning loss) via
`model.embedding.freeze` in the config.

Objective (for reference -- gensim implements this internally in Cython):
    L_SGNS = -log sigma(v_w . v_c) - sum_k log sigma(-v_k . v_c)
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

import numpy as np

from src.embeddings.vocab import Vocabulary


def train_word2vec(
    tokenized_captions: Iterable[List[str]],
    embed_dim: int = 300,
    window: int = 5,
    min_count: int = 5,
    negative: int = 5,
    epochs: int = 20,
    workers: int = 4,
    seed: int = 42,
):
    """Train a Skip-Gram Word2Vec model on cleaned, whitespace-tokenized captions."""
    from gensim.models import Word2Vec

    sentences = list(tokenized_captions)
    model = Word2Vec(
        sentences=sentences,
        vector_size=embed_dim,
        window=window,
        min_count=min_count,
        negative=negative,
        sg=1,  # skip-gram (as opposed to CBOW)
        workers=workers,
        epochs=epochs,
        seed=seed,
    )
    return model


def build_embedding_matrix_from_word2vec(vocab: Vocabulary, w2v_model, embed_dim: int, seed: int = 42) -> np.ndarray:
    """Map `vocab` word ids onto Word2Vec vectors; OOV words get a random init
    drawn from the same distribution as the trained vectors so scale matches."""
    rng = np.random.default_rng(seed)
    matrix = rng.normal(scale=0.1, size=(len(vocab), embed_dim)).astype(np.float32)

    hits = 0
    for word, idx in vocab.word2idx.items():
        if word in w2v_model.wv:
            matrix[idx] = w2v_model.wv[word]
            hits += 1
    matrix[0] = 0.0  # <pad> is always the zero vector
    coverage = hits / max(len(vocab), 1)
    return matrix, coverage


def save_word2vec(model, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(path))


def load_word2vec(path: str | Path):
    from gensim.models import Word2Vec

    return Word2Vec.load(str(path))
