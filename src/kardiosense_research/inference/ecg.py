"""Score one ECG record with a run-4 checkpoint, the way the served model prepares a recording.

Steps, in order:
1. Lead names are mapped to the model's capitalisation (AVR -> aVR); names the model does not
   use are ignored.
2. A lead that is exactly flat (peak-to-peak 0) or has a non-finite sample is dropped, so it is
   absent rather than present and empty. With no lead left, the record is refused.
3. On the raw samples, a lead whose standard deviation is at most 1e-6 x (1 + mean |value|) is
   constant; it is zeroed after preprocessing (filtering turns a stuck non-zero lead into edge
   artefacts that look like signal). The test is computed in float64, so it does not depend on
   how the samples sit in memory. The served path computes it in float32, so for a lead that
   varies by less than about 1 microvolt the two can disagree; real ADC data never vary that
   little.
4. `preprocess_ecg` (resample to 500 Hz, 10 s, band-pass, notch, z-score), the 12-lead order, then
   `v31_model_input` (flat leads absent, flat edges zeroed). An all-absent result is refused.
5. Absent leads are zero in the signal and the mask; sigmoid of the logits.
6. CARDIOMYOPATHY (masked out of training) and every class in the checkpoint's `select_exclude` are
   never returned. A class is called at probability 0.5 or more. Probabilities are rounded to 4
   decimals.

Not here, on purpose: the served product also refuses recordings without clear heartbeats and
limits which lead sets it classifies. This command does neither, and the model has no "not an ECG"
output, so every result carries `WARNING`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from kardiosense_research.config import load_frozen_record
from kardiosense_research.constants import (
    CROSSWALK_VERSION,
    LEAD_NAMES,
    MASKED_CLASS,
    SAMPLING_RATE_HZ,
)
from kardiosense_research.data.preprocess import (
    normalize_lead_names,
    preprocess_ecg,
    select_leads_by_name,
    v31_model_input,
)
from kardiosense_research.inference.readers import RawRecord
from kardiosense_research.training.checkpoints import frozen_entry, load_checkpoint, sha256

THRESHOLD = 0.5
WARNING = (
    "Research output, not a diagnosis. This command has no signal-quality check and the model has no "
    "'not an ECG' output: noise, a detached electrode or a non-ECG signal is scored as disease (random "
    "noise scored MI 0.75 on one frozen run-4 seed). Probabilities are not calibrated for any "
    "population and 0.5 is not a validated operating point."
)


class UnusableRecordError(ValueError):
    """No lead the model reads carries a signal."""


class NotFrozenError(ValueError):
    """`require_frozen` was set and a checkpoint is not one of the frozen run-4 files."""


def _is_flat(values: np.ndarray) -> bool:
    return not np.isfinite(values).all() or float(np.ptp(values)) == 0.0


def model_input(record: RawRecord) -> tuple[np.ndarray, np.ndarray, dict]:
    """(sig (12, 5000), mask (12,), notes) for one raw record, or UnusableRecordError."""
    names = normalize_lead_names(record.lead_names)
    columns = [i for i, n in enumerate(names) if n in LEAD_NAMES]
    if not columns:
        raise UnusableRecordError(
            f"none of the record's leads ({', '.join(record.lead_names)}) is one the model reads: "
            f"{', '.join(LEAD_NAMES)}"
        )
    live = [i for i in columns if not _is_flat(record.signal[:, i])]
    dropped = [names[i] for i in columns if i not in live]
    if not live:
        raise UnusableRecordError(
            "every lead is flat or has a non-finite sample: there is no ECG to score"
        )
    raw = np.asarray(record.signal[:, live], dtype=np.float32)
    live_names = [names[i] for i in live]
    raw64 = raw.astype(np.float64)  # float32 sums depend on memory layout
    constant = raw64.std(axis=0) <= 1e-6 * (1.0 + np.abs(raw64).mean(axis=0))
    cleaned = preprocess_ecg(raw, source_fs=record.fs, target_fs=SAMPLING_RATE_HZ)
    cleaned[:, constant] = 0.0
    signal, mask = select_leads_by_name(cleaned, live_names, LEAD_NAMES)
    signal, mask = v31_model_input(signal, mask)
    if not mask.any():
        raise UnusableRecordError(
            "every lead is flat after preprocessing: there is no ECG to score"
        )
    sig = signal.T * mask[:, None]
    notes = {
        "leads_dropped_flat_or_non_finite": dropped,
        "leads_constant_zeroed": [n for n, c in zip(live_names, constant, strict=True) if c],
    }
    return np.ascontiguousarray(sig, dtype=np.float32), mask.astype(np.float32), notes


class ECGPredictor:
    """One or more run-4 checkpoints. With several, probabilities are averaged over them."""

    def __init__(
        self, weights: list[str | Path], require_frozen: bool = False, device: str = "cpu"
    ):
        frozen = load_frozen_record()
        self.models, self.checkpoints, self.suppressed = [], [], {MASKED_CLASS}
        for path in weights:
            entry = frozen_entry(path, frozen)
            if entry is None and require_frozen:
                raise NotFrozenError(
                    f"{path}: SHA-256 matches none of the frozen run-4 checkpoints"
                )
            model, blob = load_checkpoint(path, device=device)
            self.models.append(model)
            self.suppressed |= set(blob.get("select_exclude") or ())
            self.checkpoints.append(
                {
                    "file": Path(path).name,
                    "sha256": entry["sha256"] if entry else sha256(path),
                    "frozen_run4_seed": entry["label"] if entry else None,
                    "epoch": blob.get("epoch"),
                }
            )
        self.label_names = list(self.models[0].label_names)
        self.device = device

    @torch.no_grad()
    def probabilities(self, sig: np.ndarray, mask: np.ndarray) -> np.ndarray:
        sig_t = torch.as_tensor(sig, dtype=torch.float32, device=self.device).unsqueeze(0)
        mask_t = torch.as_tensor(mask, dtype=torch.float32, device=self.device).unsqueeze(0)
        probs = [torch.sigmoid(m(sig_t, mask_t)[0])[0].cpu().numpy() for m in self.models]
        return np.mean(probs, axis=0)

    @torch.no_grad()
    def embedding(self, sig: np.ndarray, mask: np.ndarray) -> list[float]:
        sig_t = torch.as_tensor(sig, dtype=torch.float32, device=self.device).unsqueeze(0)
        mask_t = torch.as_tensor(mask, dtype=torch.float32, device=self.device).unsqueeze(0)
        return self.models[0].get_ecg_embedding(sig_t, mask_t)[0].cpu().tolist()

    def predict(
        self, record: RawRecord, threshold: float = THRESHOLD, with_embedding: bool = False
    ) -> dict:
        sig, mask, notes = model_input(record)
        probs = self.probabilities(sig, mask)
        kept = [
            (n, float(p))
            for n, p in zip(self.label_names, probs, strict=True)
            if n not in self.suppressed
        ]
        result = {
            "record": record.source,
            "probabilities": {n: round(p, 4) for n, p in kept},
            "predicted_labels": [n for n, p in kept if p >= threshold],
            "threshold": threshold,
            "leads_used": [n for n, m in zip(LEAD_NAMES, mask, strict=True) if m == 1.0],
            "leads_missing": [n for n, m in zip(LEAD_NAMES, mask, strict=True) if m == 0.0],
            **notes,
            "checkpoints": self.checkpoints,
            "label_crosswalk_version": CROSSWALK_VERSION,
            "WARNING": WARNING,
        }
        if len(self.models) > 1:
            result["note"] = (
                f"mean of {len(self.models)} checkpoints; the served model uses the seed-42 checkpoint alone"
            )
        if with_embedding:
            result["embedding"] = self.embedding(sig, mask)
        return result
