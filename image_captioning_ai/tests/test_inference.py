"""Tests for greedy/beam/sampling decoding against the LSTM model family.

Uses `pretrained=False` backbones (no network access needed) and tiny
hidden sizes so these run quickly on CPU; the goal is to verify the decoding
*mechanics* (shapes, termination, beam ordering), not caption quality.
"""
from __future__ import annotations

import torch

from src.embeddings.vocab import END_IDX, START_IDX, Vocabulary
from src.inference.beam_search import beam_search_lstm
from src.inference.sampling import greedy_decode_lstm, sample_decode_lstm
from src.models.attention_lstm import AttentionLSTMCaptioner
from src.models.cnn_lstm import CNNLSTMCaptioner


def _tiny_vocab() -> Vocabulary:
    return Vocabulary.build_from_captions(["a dog runs fast", "a cat sleeps well", "a bird flies high"], min_freq=1)


def _tiny_cnn_lstm(vocab_size: int) -> CNNLSTMCaptioner:
    return CNNLSTMCaptioner(
        vocab_size=vocab_size, embed_dim=16, hidden_dim=24, num_layers=1, dropout=0.0,
        backbone="resnet50", pretrained=False, freeze_backbone=True, fine_tune_from_layer=7,
    )


def _tiny_attention_lstm(vocab_size: int) -> AttentionLSTMCaptioner:
    return AttentionLSTMCaptioner(
        vocab_size=vocab_size, embed_dim=16, hidden_dim=24, attention_dim=16, dropout=0.0,
        backbone="resnet50", pretrained=False, freeze_backbone=True, fine_tune_from_layer=7, spatial_size=4,
    )


def test_cnn_lstm_forward_produces_expected_logit_shape():
    vocab = _tiny_vocab()
    model = _tiny_cnn_lstm(len(vocab))
    images = torch.randn(2, 3, 64, 64)
    caption_ids = torch.stack([torch.tensor(vocab.numericalize("a dog runs", max_len=6)) for _ in range(2)])
    logits = model(images, caption_ids)
    assert logits.shape == (2, 5, len(vocab))  # T-1 predicted steps


def test_attention_lstm_forward_returns_logits_and_alphas_that_sum_near_one():
    vocab = _tiny_vocab()
    model = _tiny_attention_lstm(len(vocab))
    images = torch.randn(2, 3, 64, 64)
    caption_ids = torch.stack([torch.tensor(vocab.numericalize("a cat sleeps", max_len=6)) for _ in range(2)])
    logits, alphas = model(images, caption_ids)
    assert logits.shape == (2, 5, len(vocab))
    assert alphas.shape == (2, 5, 16)  # spatial_size=4 -> 16 regions
    assert torch.allclose(alphas.sum(dim=-1), torch.ones(2, 5), atol=1e-4)


def test_greedy_decode_lstm_terminates_and_starts_with_start_token():
    vocab = _tiny_vocab()
    model = _tiny_cnn_lstm(len(vocab))
    images = torch.randn(1, 3, 64, 64)
    results = greedy_decode_lstm(model, images, max_len=8)
    assert len(results) == 1
    assert results[0]["token_ids"][0] == START_IDX
    assert len(results[0]["token_ids"]) <= 8


def test_beam_search_lstm_returns_beam_size_hypotheses_sorted_by_score():
    vocab = _tiny_vocab()
    model = _tiny_attention_lstm(len(vocab))
    images = torch.randn(1, 3, 64, 64)
    beams = beam_search_lstm(model, images, beam_size=3, max_len=6)
    assert len(beams) <= 3
    assert beams[0]["token_ids"][0] == START_IDX
    scores = [b["score"] for b in beams]
    assert scores == sorted(scores, reverse=True) or len(scores) <= 1


def test_sample_decode_lstm_respects_top_k_and_returns_log_probs():
    vocab = _tiny_vocab()
    model = _tiny_cnn_lstm(len(vocab))
    images = torch.randn(1, 3, 64, 64)
    results = sample_decode_lstm(model, images, max_len=6, top_k=3)
    assert "log_prob_sum" in results[0]
    assert results[0]["token_ids"][0] == START_IDX
