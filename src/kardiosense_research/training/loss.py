"""Masked binary cross-entropy: a record contributes a loss term for a class only where its source
labelled that class.

The training pool mixes sources that label different classes (CODE-15 % labels NORM, AFIB and CD;
CinC 2017 labels AFIB only). Without the `known` mask every unlabelled class would be trained as a
negative. `positive_weights` counts only known entries for the same reason.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def masked_bce_with_logits(logits, targets, known, pos_weight=None):
    """BCE over the entries where `known` is 1.0. All three are (batch, n_classes)."""
    per_term = F.binary_cross_entropy_with_logits(
        logits, targets, pos_weight=pos_weight, reduction="none"
    )
    kept = known.to(per_term.dtype)
    denominator = kept.sum()
    if denominator == 0:
        return logits.sum() * 0.0  # nothing labelled in this batch: no gradient, not a NaN
    return (per_term * kept).sum() / denominator


def masked_loss_parts(logits, y, known, pos_weight):
    """Masked BCE terms, (batch, classes), with the unlabelled entries already zeroed."""
    per_term = F.binary_cross_entropy_with_logits(
        logits, y, pos_weight=pos_weight, reduction="none"
    )
    return per_term * known.to(per_term.dtype)


def positive_weights(targets, known, max_weight=20.0, power=1.0):
    """Per-class (known negatives / known positives) ** power, capped at `max_weight`.

    A class with no known positive keeps weight 1.0.
    """
    kept = known.to(torch.float32)
    positives = (targets.to(torch.float32) * kept).sum(dim=0)
    negatives = ((1.0 - targets.to(torch.float32)) * kept).sum(dim=0)
    weights = torch.ones_like(positives)
    usable = positives > 0
    weights[usable] = (negatives[usable] / positives[usable]).pow(power).clamp(max=max_weight)
    return weights


def unknown_flip_invariant(logits, targets, known, pos_weight=None) -> bool:
    """True when flipping every unknown target leaves the loss unchanged.

    A cheap guard run before training: if a loader marked an unlabelled class as known, flipping
    its targets would move the loss.
    """
    flipped = targets.clone()
    unknown = known <= 0
    flipped[unknown] = 1.0 - flipped[unknown]
    a = masked_bce_with_logits(logits, targets, known, pos_weight=pos_weight)
    b = masked_bce_with_logits(logits, flipped, known, pos_weight=pos_weight)
    return bool(torch.allclose(a, b))
