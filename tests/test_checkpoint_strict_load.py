"""Strict load of a frozen run-4 checkpoint into the packaged model.

The weights are not in this repository. Point KARDIOSENSE_RUN4_CHECKPOINT at one of the three frozen
run-4 files (v31_backbone_r4_seed42.pt, ...seed43.pt, ...seed44.pt) to run this test; it is skipped
otherwise.
"""

import os
from pathlib import Path

import pytest
import torch

from kardiosense_research.config import load_frozen_record
from kardiosense_research.constants import CLASS_LABELS
from kardiosense_research.models.ecg import KardioSenseECGModelV31, count_parameters
from kardiosense_research.training.checkpoints import frozen_entry, load_checkpoint

CHECKPOINT = os.environ.get("KARDIOSENSE_RUN4_CHECKPOINT")
pytestmark = pytest.mark.skipif(
    not CHECKPOINT, reason="set KARDIOSENSE_RUN4_CHECKPOINT to a frozen run-4 checkpoint"
)


def test_frozen_checkpoint_loads_strictly_and_matches_its_record():
    path = Path(CHECKPOINT)
    frozen = load_frozen_record()
    entry = frozen_entry(path, frozen)
    assert entry is not None, f"{path.name}: SHA-256 is not one of the frozen run-4 checkpoints"
    assert path.stat().st_size == entry["bytes"]

    blob = torch.load(path, map_location="cpu", weights_only=True)
    assert blob["config"] == frozen["config"]
    assert blob["epoch"] == entry["epoch"] and blob["val_select_auprc"] == pytest.approx(
        entry["val_select_auprc"]
    )
    assert (
        blob["select_exclude"] == ["CARDIOMYOPATHY"] and blob["label_crosswalk_version"] == "v3.1"
    )
    assert blob["recipe"] == frozen["recipe"]
    assert len(blob["state_dict"]) == 92

    model = KardioSenseECGModelV31.from_config(blob["config"])
    model.load_state_dict(blob["state_dict"], strict=True)
    assert count_parameters(model) == 2_241_512

    model, _ = load_checkpoint(path)
    torch.manual_seed(0)
    with torch.no_grad():
        logits, attention = model(torch.randn(2, 12, 5000), torch.ones(2, 12))
    assert logits.shape == (2, len(CLASS_LABELS)) and attention.shape == (2, 79)
