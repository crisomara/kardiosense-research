"""Masked per-class metrics and the scoring passes used during and after training.

Every metric uses only the rows where the source labelled the class (`known` > 0). A class with
no labelled rows, or with only one outcome among them, has no AUROC (None), never a number.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from kardiosense_research.constants import CLASS_LABELS

DEFAULT_SELECT_EXCLUDE = ("CARDIOMYOPATHY",)


def class_auroc_masked(y_true, y_score, known, class_labels=CLASS_LABELS):
    """Per-class AUROC using only the rows where the source labelled that class."""
    out = {}
    for i, label in enumerate(class_labels):
        rows = known[:, i] > 0
        truth = y_true[rows, i]
        if rows.sum() == 0 or truth.min() == truth.max():
            out[label] = None
            continue
        out[label] = float(roc_auc_score(truth, y_score[rows, i]))
    return out


def macro_auroc(per_class):
    values = [v for v in per_class.values() if v is not None]
    return float(np.mean(values)) if values else None


def class_auprc_masked(y_true, y_score, known, class_labels=CLASS_LABELS):
    """Per-class average precision using only the rows where the source labelled that class."""
    out = {}
    for i, label in enumerate(class_labels):
        rows = known[:, i] > 0
        truth = y_true[rows, i]
        if rows.sum() == 0 or truth.sum() == 0:
            out[label] = None
            continue
        out[label] = float(average_precision_score(truth, y_score[rows, i]))
    return out


def macro_over(per_class, exclude=()):
    """Mean of the available per-class values, leaving out the classes in `exclude`."""
    values = [v for k, v in per_class.items() if v is not None and k not in exclude]
    return float(np.mean(values)) if values else None


def known_positive_counts(y_true, known, class_labels=CLASS_LABELS):
    return {
        label: int(((y_true[:, i] > 0) & (known[:, i] > 0)).sum())
        for i, label in enumerate(class_labels)
    }


@torch.no_grad()
def evaluate(
    model,
    loader,
    device,
    lead_mask=None,
    select_exclude=DEFAULT_SELECT_EXCLUDE,
    return_arrays=False,
):
    """Score a loader. `lead_mask` (12,) restricts to a lead configuration by zeroing the other leads.

    `select_auprc` (macro AUPRC without the classes in `select_exclude`) is the checkpoint
    selection metric of the training loop.
    """
    model.eval()
    scores, truths, knowns, sources = [], [], [], []
    for batch in loader:
        sig, mask, y, known, source = batch[:5]
        sig, mask = sig.to(device), mask.to(device)
        if lead_mask is not None:
            keep = lead_mask.to(device)
            sig = sig * keep[None, :, None]
            mask = mask * keep[None, :]
        logits, _ = model(sig, mask)
        scores.append(torch.sigmoid(logits).cpu().numpy())
        truths.append(y.numpy())
        knowns.append(known.numpy())
        sources.append(np.asarray(source))
    y_score, y_true = np.concatenate(scores), np.concatenate(truths)
    known, source = np.concatenate(knowns), np.concatenate(sources)
    per_class = class_auroc_masked(y_true, y_score, known)
    per_class_auprc = class_auprc_masked(y_true, y_score, known)
    result = {
        "n": int(len(y_true)),
        "per_class_auroc": per_class,
        "macro_auroc": macro_auroc(per_class),
        "per_class_auprc": per_class_auprc,
        "macro_auprc": macro_over(per_class_auprc),
        "select_auroc": macro_over(per_class, select_exclude),
        "select_auprc": macro_over(per_class_auprc, select_exclude),
        "n_positive": known_positive_counts(y_true, known),
        "by_source": {},
    }
    for s in sorted({int(v) for v in source}):
        rows = source == s
        result["by_source"][s] = class_auroc_masked(y_true[rows], y_score[rows], known[rows])
    if return_arrays:
        result["arrays"] = (y_true, y_score, known)
    return result


@torch.no_grad()
def collect_outputs(model, loader, device):
    """Probabilities, the 256-d embedding and the labels for one loader, in loader order."""
    model.eval()
    scores, embeddings, truths, knowns, sources = [], [], [], [], []
    for batch in loader:
        sig, mask, y, known, source = batch[:5]
        sig, mask = sig.to(device), mask.to(device)
        logits, _ = model(sig, mask)
        scores.append(torch.sigmoid(logits).cpu().numpy())
        embeddings.append(model.get_ecg_embedding(sig, mask).cpu().numpy().astype(np.float16))
        truths.append(y.numpy())
        knowns.append(known.numpy())
        sources.append(np.asarray(source))
    return {
        "scores": np.concatenate(scores),
        "embeddings": np.concatenate(embeddings),
        "truths": np.concatenate(truths),
        "known": np.concatenate(knowns),
        "source": np.concatenate(sources),
    }
