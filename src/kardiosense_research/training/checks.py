"""Checks run before and around training.

`label_mask_check`: per training source, a class the source never labels must be unknown, and
flipping its targets must not move the loss. It guards against a loader that marks an unlabelled
class as known, which would silently train invented negatives.

`deterministic_checks`: the numbers of a full rebuild that do not depend on the GPU (cache record
counts, split sizes, pos_weight to 4 decimals, records per epoch), compared with run 4.
"""

from __future__ import annotations

import json

import numpy as np
import torch

from kardiosense_research.constants import CLASS_LABELS
from kardiosense_research.data.dataset import (
    CappedShareSampler,
    PooledCacheDataset,
    cache_path,
    load_cache,
)
from kardiosense_research.training.loss import unknown_flip_invariant
from kardiosense_research.training.train import TrainingPlan, capped_mask


def label_mask_check(plan: TrainingPlan, rows_per_source: int = 32) -> list[str]:
    """Before any training: per source, a class the source never labels must be unknown, and flipping
    its targets must not move the loss. Returns one line per source; raises on a failure."""
    lines = []
    for s, path in enumerate(plan.train_paths):
        meta = load_cache(path)["meta"]
        unlabelled = [i for i, c in enumerate(CLASS_LABELS) if meta["known_per_class"][c] == 0]
        rows = [r for source, r in plan.train_idx if source == s][:rows_per_source]
        if not rows:
            continue
        Y_s, K_s = PooledCacheDataset([path], [(0, r) for r in rows]).labels_and_known()
        if K_s[:, unlabelled].sum() != 0:
            raise SystemExit(f"{plan.train_sources[s]}: an unlabelled class has known=1")
        logits = torch.randn(len(rows), len(CLASS_LABELS))
        if not unknown_flip_invariant(
            logits, torch.from_numpy(Y_s), torch.from_numpy(K_s), plan.pos_weight
        ):
            raise SystemExit(
                f"{plan.train_sources[s]}: flipping unlabelled targets changed the loss"
            )
        lines.append(
            f"mask ok  {plan.train_sources[s]:16s} unlabelled classes: {[CLASS_LABELS[i] for i in unlabelled]}"
        )
    return lines


def deterministic_checks(plan: TrainingPlan, cache_dir) -> dict:
    """Compare a rebuild with the run-4 numbers that do not depend on the GPU: cache record counts,
    split sizes, pos_weight (4 decimals) and records per epoch. Returns {check: {expected, got, ok}}."""
    expected = plan.run_config["expected"]
    out = {}
    for source, n in expected["cache_records"].items():
        path = cache_path(cache_dir, source)
        if path.exists():
            got = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))["n_records"]
            out[f"cache_records.{source}"] = {"expected": n, "got": got, "ok": got == n}
    out["n_train"] = {
        "expected": expected["n_train"],
        "got": len(plan.train_idx),
        "ok": len(plan.train_idx) == expected["n_train"],
    }
    out["n_val"] = {
        "expected": expected["n_val"],
        "got": len(plan.val_idx),
        "ok": len(plan.val_idx) == expected["n_val"],
    }
    got_pw = [round(float(v), 4) for v in plan.pos_weight]
    out["pos_weight"] = {
        "expected": expected["pos_weight"],
        "got": got_pw,
        "ok": bool(np.allclose(got_pw, expected["pos_weight"], atol=1e-4)),
    }
    sampler = CappedShareSampler(capped_mask(plan), plan.run_config["source_share_cap"], seed=0)
    out["records_per_epoch"] = {
        "expected": expected["records_per_epoch"],
        "got": len(sampler),
        "ok": len(sampler) == expected["records_per_epoch"],
    }
    return out
