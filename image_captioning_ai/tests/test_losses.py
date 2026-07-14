"""Tests for the five loss modules in `src/losses/`."""
from __future__ import annotations

import torch

from src.losses.attention_regularization import AttentionRegularizationLoss
from src.losses.caption_loss import CaptionCrossEntropyLoss
from src.losses.contrastive_loss import ImageTextContrastiveLoss
from src.losses.image_text_matching_loss import ImageTextMatchingLoss, build_itm_batch, sample_hard_negative_indices
from src.losses.reinforcement_loss import SCSTCombinedLoss, SelfCriticalLoss


def test_caption_cross_entropy_ignores_pad_positions():
    torch.manual_seed(0)
    vocab_size = 10
    criterion = CaptionCrossEntropyLoss(pad_idx=0, label_smoothing=0.0)

    logits = torch.randn(2, 5, vocab_size)
    targets = torch.tensor([[1, 2, 3, 0, 0], [1, 2, 0, 0, 0]])
    loss_with_pad = criterion(logits, targets)

    # Manually verify against only the non-pad positions.
    mask = targets != 0
    manual = torch.nn.functional.cross_entropy(logits[mask], targets[mask])
    assert torch.allclose(loss_with_pad, manual, atol=1e-5)


def test_attention_regularization_penalizes_uneven_coverage():
    torch.manual_seed(0)
    loss_fn = AttentionRegularizationLoss(lambda_weight=1.0)

    # Perfectly uniform coverage (sums to exactly 1 per region) -> ~0 penalty.
    num_steps, num_regions = 4, 4
    uniform = torch.full((1, num_steps, num_regions), 1.0 / num_steps)
    assert loss_fn(uniform).item() < 1e-5

    # Degenerate case: all attention mass on one region every step -> high penalty.
    degenerate = torch.zeros(1, num_steps, num_regions)
    degenerate[:, :, 0] = 1.0
    assert loss_fn(degenerate).item() > loss_fn(uniform).item()


def test_image_text_contrastive_loss_is_lower_for_aligned_embeddings():
    torch.manual_seed(0)
    loss_fn = ImageTextContrastiveLoss(temperature=0.1)

    batch_size, dim = 8, 16
    shared = torch.randn(batch_size, dim)
    aligned_loss = loss_fn(shared, shared + 0.01 * torch.randn(batch_size, dim))

    random_text = torch.randn(batch_size, dim)
    random_loss = loss_fn(shared, random_text)

    assert aligned_loss.item() < random_loss.item()


def test_sample_hard_negative_indices_excludes_the_diagonal():
    torch.manual_seed(0)
    image_embeds = torch.randn(6, 8)
    text_embeds = torch.randn(6, 8)
    neg_idx = sample_hard_negative_indices(image_embeds, text_embeds)
    assert (neg_idx != torch.arange(6)).all()


def test_build_itm_batch_is_balanced():
    torch.manual_seed(0)
    image_embeds = torch.randn(5, 8)
    text_embeds = torch.randn(5, 8)
    image_idx, text_idx, labels = build_itm_batch(image_embeds, text_embeds)
    assert labels.sum().item() == 5  # exactly 5 positives
    assert len(labels) == 10  # 5 positives + 5 negatives


def test_image_text_matching_loss_runs_and_is_nonnegative():
    loss_fn = ImageTextMatchingLoss()
    logits = torch.randn(6)
    labels = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    loss = loss_fn(logits, labels)
    assert loss.item() >= 0.0


def test_self_critical_loss_rewards_positive_advantage():
    log_probs = torch.tensor([-2.0, -2.0])
    reward_sampled = torch.tensor([1.0, 0.0])
    reward_greedy = torch.tensor([0.5, 0.5])
    loss_fn = SelfCriticalLoss()
    loss = loss_fn(log_probs, reward_sampled, reward_greedy)
    # advantage = [0.5, -0.5]; loss = -(advantage * log_probs).mean() = -((0.5*-2)+(-0.5*-2))/2 = 0
    assert torch.allclose(loss, torch.tensor(0.0), atol=1e-5)


def test_scst_combined_loss_blends_lm_and_rl():
    lm_loss = torch.tensor(2.0)
    log_probs = torch.tensor([-1.0])
    reward_sampled = torch.tensor([1.0])
    reward_greedy = torch.tensor([0.0])
    combined = SCSTCombinedLoss(alpha=0.5)
    total = combined(lm_loss, log_probs, reward_sampled, reward_greedy)
    rl_loss = -((reward_sampled - reward_greedy) * log_probs).mean()
    expected = 0.5 * lm_loss + 0.5 * rl_loss
    assert torch.allclose(total, expected)
