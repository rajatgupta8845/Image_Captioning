"""Pretrained GloVe vector loading + vocabulary alignment.

GloVe is trained externally (co-occurrence-based weighted least squares,
see the loss formula in the project README) -- this module only loads the
released `.txt` vectors and maps them onto our task-specific vocabulary,
randomly initializing any word GloVe never saw.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
from tqdm import tqdm

from src.embeddings.vocab import Vocabulary


def load_glove_vectors(path: str | Path, expected_dim: int) -> Dict[str, np.ndarray]:
    """Parse a GloVe `.txt` file (e.g. glove.6B.300d.txt) into a word -> vector dict."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"GloVe vectors not found at {path}. Download from "
            f"https://nlp.stanford.edu/projects/glove/ and set "
            f"model.embedding.pretrained_path in the config."
        )
    vectors: Dict[str, np.ndarray] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc=f"Loading GloVe vectors from {path.name}"):
            parts = line.rstrip().split(" ")
            word, values = parts[0], parts[1:]
            if len(values) != expected_dim:
                continue
            vectors[word] = np.asarray(values, dtype=np.float32)
    return vectors


def build_embedding_matrix_from_glove(
    vocab: Vocabulary, glove_vectors: Dict[str, np.ndarray], embed_dim: int, seed: int = 42
):
    """Align `vocab` to GloVe vectors. Missing words get a random vector drawn
    from GloVe's own empirical mean/std so magnitudes stay comparable."""
    rng = np.random.default_rng(seed)
    if glove_vectors:
        stacked = np.stack(list(glove_vectors.values()))
        mean, std = stacked.mean(axis=0), stacked.std(axis=0)
    else:
        mean, std = np.zeros(embed_dim), np.ones(embed_dim) * 0.1

    matrix = np.zeros((len(vocab), embed_dim), dtype=np.float32)
    hits = 0
    for word, idx in vocab.word2idx.items():
        if word in glove_vectors:
            matrix[idx] = glove_vectors[word]
            hits += 1
        else:
            matrix[idx] = rng.normal(loc=mean, scale=std).astype(np.float32)
    matrix[0] = 0.0  # <pad>
    coverage = hits / max(len(vocab), 1)
    return matrix, coverage
