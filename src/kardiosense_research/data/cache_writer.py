"""Write a v3.1 signal cache: one format for every source, 12 leads, labels plus a `known` mask.

Format (`np.savez`, uncompressed so `X` can be memory-mapped at training time):

  X        (n, 5000, 12) float16  preprocessed signal, PTB-XL lead order, 500 Hz, 10 s
  mask     (n, 12)       float32  1.0 where the lead was present in the source
  Y        (n, 7)        float32  multi-hot over `CLASS_LABELS`
  Y_known  (n, 7)        float32  1.0 where the source labelled that class (see `data.labels`)
  ids      (n,)          str      record or exam identifier in the source
  groups   (n,)          str      patient identifier (PTB-XL, CODE-15 %, SPH only)

plus `<cache>.json` with the crosswalk version, the lead and class names, per-class counts and the
reasons records were skipped. `data.dataset.load_cache` reads this format.

Large sources do not fit in RAM (Chapman-Shaoxing/Ningbo is about 5.4 GB of float16), so the signal
array is streamed to a scratch file when it would exceed `SPILL_THRESHOLD_BYTES`. Set the
`KARDIOSENSE_CACHE_SPILL_DIR` environment variable to a local folder with free space at least the
size of the cache being built.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kardiosense_research.constants import (
    CACHE_FORMAT_VERSION,
    CLASS_LABELS,
    LEAD_NAMES,
    N_SAMPLES,
)
from kardiosense_research.data.labels import LABEL_CROSSWALK_VERSION

CACHE_LEADS: tuple[str, ...] = tuple(LEAD_NAMES)
SPILL_DIR_ENV = "KARDIOSENSE_CACHE_SPILL_DIR"
SPILL_THRESHOLD_BYTES = 512 * 1024 * 1024
"""Above this size the signal array is streamed to a scratch file instead of held in RAM.

`np.savez` writes through `nditer`, so saving a memory map streams rather than loading the array.
"""

FLAT_LEAD_STD = 1e-6
"""A preprocessed lead with less spread than this carried no signal (CODE-15 % and SPH builders)."""


def scratch_dir() -> Path:
    """The scratch folder: `KARDIOSENSE_CACHE_SPILL_DIR`, or the system temporary folder."""
    directory = Path(os.environ.get(SPILL_DIR_ENV) or tempfile.gettempdir())
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def spill_for(out_path: str | Path) -> Path:
    """Scratch file for one cache's signal array."""
    return scratch_dir() / (Path(out_path).stem + ".X.building.npy")


@dataclass
class Sink:
    """Collects records. Small sources stay in RAM; large ones stream X to a scratch file.

    The scratch file is written sequentially and closed before it is read, never held as a
    writable mapping: a large dirty mapping can outgrow free RAM before the operating system
    flushes it. `finalize_x` then maps the finished file read-only.
    """

    n_max: int
    n_classes: int
    spill_path: Path | None = None

    def __post_init__(self) -> None:
        shape = (self.n_max, N_SAMPLES, len(CACHE_LEADS))
        nbytes = int(np.prod(shape, dtype=np.int64)) * np.dtype(np.float16).itemsize
        self._spill: Path | None = None
        self._handle = None
        self.X: np.ndarray | None = None
        if self.spill_path is not None and nbytes > SPILL_THRESHOLD_BYTES:
            self._spill = Path(self.spill_path)
            self._spill.parent.mkdir(parents=True, exist_ok=True)
            self._handle = open(self._spill, "wb")  # closed in finalize_x or release
            print(f"[sink] X would be {nbytes / 1e9:.1f} GB: streaming to {self._spill}")
        else:
            self.X = np.empty(shape, dtype=np.float16)
        self.mask = np.empty((self.n_max, len(CACHE_LEADS)), dtype=np.float32)
        self.Y = np.empty((self.n_max, self.n_classes), dtype=np.float32)
        self.known = np.empty((self.n_max, self.n_classes), dtype=np.float32)
        self.ids: list[str] = []
        self.groups: list[str] = []
        self.count = 0
        self.skipped: dict[str, int] = {}

    @property
    def spilling(self) -> bool:
        return self._spill is not None

    def add(self, signal, mask, labels, known, record_id, group=None) -> None:
        """`group` is the patient, for sources with repeat patients; all-or-none per cache."""
        if self._handle is not None:
            self._handle.write(np.ascontiguousarray(signal, dtype=np.float16).tobytes())
        else:
            self.X[self.count] = signal
        self.mask[self.count] = mask
        self.Y[self.count] = labels
        self.known[self.count] = known
        self.ids.append(str(record_id))
        if group is not None:
            self.groups.append(str(group))
        self.count += 1

    def skip(self, reason: str, n: int = 1) -> None:
        self.skipped[reason] = self.skipped.get(reason, 0) + n

    def finalize_x(self) -> np.ndarray:
        """The (count, 5000, 12) signal array: an in-RAM slice, or a read-only map of the spill."""
        shape = (self.count, N_SAMPLES, len(CACHE_LEADS))
        if self._handle is None and not self.spilling:
            return self.X[: self.count]
        if self._handle is not None:
            self._handle.flush()
            self._handle.close()
            self._handle = None
        written = self._spill.stat().st_size
        expected = int(np.prod(shape, dtype=np.int64)) * np.dtype(np.float16).itemsize
        if written != expected:
            raise OSError(f"{self._spill}: wrote {written} bytes, expected {expected} for {shape}")
        return np.memmap(self._spill, dtype=np.float16, mode="r", shape=shape)

    def release(self) -> None:
        """Close and delete the scratch file, if any. Safe to call twice."""
        if self._handle is not None:
            self._handle.close()
            self._handle = None
        self.X = None
        if self._spill is not None:
            self._spill.unlink(missing_ok=True)
            self._spill = None


def finite_or_skip(sink: Sink, signal: np.ndarray, record_id: str) -> bool:
    """One NaN sample survives filtfilt as an all-NaN channel; such records are skipped."""
    if not np.isfinite(signal).all():
        print(f"[skip] {record_id}: non-finite after preprocessing")
        sink.skip("non_finite")
        return False
    return True


def save_cache(
    path: str | Path,
    sink: Sink,
    *,
    source: str,
    class_labels: tuple[str, ...] = CLASS_LABELS,
    extra_meta: dict | None = None,
) -> Path:
    """Write `<path>` and its `.json` sidecar from a filled sink, then release the sink."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = sink.count
    X = sink.finalize_x()
    mask, Y, known = sink.mask[:n], sink.Y[:n], sink.known[:n]
    arrays = {"X": X, "mask": mask, "Y": Y, "Y_known": known, "ids": np.array(sink.ids, dtype=str)}
    if sink.groups:
        if len(sink.groups) != n:
            raise ValueError(
                f"{source}: {len(sink.groups)} patient ids for {n} records; groups are all-or-none"
            )
        arrays["groups"] = np.array(sink.groups, dtype=str)
    np.savez(path, **arrays)
    meta = {
        "cache_format": CACHE_FORMAT_VERSION,
        "label_crosswalk_version": LABEL_CROSSWALK_VERSION,
        "source": source,
        "n_records": int(n),
        "n_samples": int(N_SAMPLES),
        "lead_names": list(CACHE_LEADS),
        "class_labels": list(class_labels),
        "positives_per_class": {c: int(Y[:, i].sum()) for i, c in enumerate(class_labels)},
        "known_per_class": {c: int(known[:, i].sum()) for i, c in enumerate(class_labels)},
        "records_with_no_positive": int((Y.sum(axis=1) == 0).sum()),
        "n_patients": int(len(set(sink.groups))) if sink.groups else None,
        "leads_present_mean": [float(v) for v in mask.mean(axis=0)] if n else [],
        "skipped": sink.skipped,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **(extra_meta or {}),
    }
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"wrote {path}: {n:,} records, {X.nbytes / 1e9:.2f} GB float16; skipped {sink.skipped}")
    del X, arrays  # drop the map before the scratch file is deleted (Windows keeps mapped files)
    sink.release()
    return path
