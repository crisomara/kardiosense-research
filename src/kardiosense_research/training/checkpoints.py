"""Checkpoint files of the ECG backbone: write, read, verify.

A best checkpoint `<label>.pt` holds `state_dict`, `config` (architecture, leads, classes, label
names), `label`, `epoch`, `val_macro_auroc`, `val_select_auprc`, `select_exclude`,
`label_crosswalk_version`, `history` and `recipe`. It contains tensors and plain Python values
only, so it loads with `torch.load(..., weights_only=True)`.

The resume file `<label>.last.pt` also holds optimiser, scheduler and RNG state. It is read with
`weights_only=False`, which unpickles code: only ever resume from a file your own run wrote.
`<label>.complete.json` marks a finished seed; a finished seed with the same recipe is skipped.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from kardiosense_research.constants import CROSSWALK_VERSION
from kardiosense_research.models.ecg import KardioSenseECGModelV31


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def recipe_matches(recorded: dict | None, recipe: dict) -> bool:
    return recorded is not None and recorded == json.loads(json.dumps(recipe))


def save_checkpoint(
    model,
    path,
    label,
    epoch,
    val_macro_auroc,
    recipe,
    select_exclude,
    history=None,
    val_select_auprc=None,
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": model.config(),
            "label": label,
            "epoch": epoch,
            "val_macro_auroc": val_macro_auroc,
            "val_select_auprc": val_select_auprc,
            "select_exclude": list(select_exclude),
            "label_crosswalk_version": CROSSWALK_VERSION,
            "history": history or [],
            "recipe": recipe,
        },
        path,
    )
    return path


def load_checkpoint(path, device="cpu", dropout=0.3):
    """Load a best checkpoint (weights_only=True) into the model class, strictly; returns (model, blob)."""
    blob = torch.load(path, map_location=device, weights_only=True)
    if blob.get("label_crosswalk_version") != CROSSWALK_VERSION:
        raise ValueError(
            f"{path} was trained under crosswalk {blob.get('label_crosswalk_version')!r}; "
            f"this package is {CROSSWALK_VERSION!r}"
        )
    model = KardioSenseECGModelV31.from_config(blob["config"], dropout=dropout)
    model.load_state_dict(blob["state_dict"], strict=True)
    model.eval()
    return model.to(device), blob


def complete_marker(directory, label) -> Path:
    return Path(directory, f"{label}.complete.json")


def find_partial(ckpt_dir, label, recipe) -> Path | None:
    """The per-epoch state of a run that was cut off, if it was trained under the same recipe."""
    path = Path(ckpt_dir, f"{label}.last.pt")
    if path.exists():
        if recipe_matches(
            torch.load(path, map_location="cpu", weights_only=False).get("recipe"), recipe
        ):
            return path
        print(f"[recipe differs] {path} was trained under another recipe; not continued")
    return None


def resolve_checkpoint(ckpt_dir, label, recipe) -> Path | None:
    """The best checkpoint of a finished seed with the same recipe, if any."""
    best, marker = Path(ckpt_dir, f"{label}.pt"), complete_marker(ckpt_dir, label)
    if best.exists() and marker.exists():
        if recipe_matches(json.loads(marker.read_text(encoding="utf-8")).get("recipe"), recipe):
            return best
        print(
            f"[recipe differs] {label} in {ckpt_dir} was trained under another recipe; training it again"
        )
    return None


def frozen_entry(path: str | Path, frozen_record: dict) -> dict | None:
    """The frozen-record entry whose SHA-256 equals the file's, else None."""
    digest = sha256(path)
    return next((s for s in frozen_record["seeds"] if s["sha256"] == digest), None)


def describe(path: str | Path) -> dict:
    """Hash, size and recorded settings of a checkpoint, for a frozen record of your own run."""
    path = Path(path)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    label = ck.get("label", path.stem)
    return {
        "file": path.name,
        "sha256": sha256(path),
        "bytes": path.stat().st_size,
        "label": label,
        "epoch": ck.get("epoch"),
        "val_macro_auroc": ck.get("val_macro_auroc"),
        "val_select_auprc": ck.get("val_select_auprc"),
        "label_crosswalk_version": ck.get("label_crosswalk_version"),
        "recipe": ck.get("recipe"),
        "config": ck.get("config"),
        "finished": complete_marker(path.parent, label).exists(),
    }
