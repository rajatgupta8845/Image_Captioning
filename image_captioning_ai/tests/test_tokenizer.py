"""Tests for the manual `Vocabulary` (word-level tokenization) and, where a
network/model cache is available, the HuggingFace tokenizer wrapper."""
from __future__ import annotations

import pytest

from src.embeddings.vocab import END_IDX, PAD_IDX, START_IDX, UNK_IDX, Vocabulary


def test_vocabulary_special_tokens_have_fixed_indices():
    vocab = Vocabulary()
    assert vocab.word2idx["<pad>"] == PAD_IDX
    assert vocab.word2idx["<start>"] == START_IDX
    assert vocab.word2idx["<end>"] == END_IDX
    assert vocab.word2idx["<unk>"] == UNK_IDX


def test_build_from_captions_respects_min_freq():
    captions = ["a dog runs", "a dog barks", "a cat sleeps"]
    vocab = Vocabulary.build_from_captions(captions, min_freq=2)
    assert "a" in vocab.word2idx
    assert "dog" in vocab.word2idx
    assert "cat" not in vocab.word2idx  # appears once, below min_freq


def test_numericalize_adds_special_tokens_and_pads():
    vocab = Vocabulary.build_from_captions(["a dog runs fast"], min_freq=1)
    ids = vocab.numericalize("a dog runs", max_len=8)
    assert len(ids) == 8
    assert ids[0] == START_IDX
    assert END_IDX in ids
    assert ids[-1] == PAD_IDX


def test_numericalize_truncates_long_captions():
    vocab = Vocabulary.build_from_captions(["one two three four five six seven"], min_freq=1)
    ids = vocab.numericalize("one two three four five six seven", max_len=5)
    assert len(ids) == 5
    assert ids[0] == START_IDX
    assert ids[-1] == END_IDX


def test_decode_strips_special_tokens_and_stops_at_end():
    vocab = Vocabulary.build_from_captions(["a dog runs fast"], min_freq=1)
    ids = vocab.numericalize("a dog runs", max_len=10)
    decoded = vocab.decode(ids)
    assert decoded == "a dog runs"


def test_vocabulary_save_and_load_roundtrip(tmp_path):
    vocab = Vocabulary.build_from_captions(["a dog runs", "a cat sleeps"], min_freq=1)
    path = tmp_path / "vocab.json"
    vocab.save(path)
    reloaded = Vocabulary.load(path)
    assert reloaded.word2idx == vocab.word2idx


def test_get_tokenizer_gpt2_if_network_available():
    pytest.importorskip("transformers")
    from src.embeddings.tokenizer_utils import get_tokenizer

    try:
        tokenizer = get_tokenizer("gpt2")
    except Exception:
        pytest.skip("gpt2 tokenizer not available offline in this environment")
    assert tokenizer.pad_token is not None
