"""Read one raw ECG record into (samples, leads) float32, its lead names and its sampling rate.

Supported:
- WFDB: a record path with or without extension (`.hea` with `.dat` or `.mat`), read with
  `wfdb.rdrecord`; physical units, names and rate come from the header.
- CSV: a header row of lead names, one row per sample; `fs` is required.
- NumPy `.npy`: a (samples, leads) array; `fs` and `leads` are required.

For WFDB and CSV records, `leads` (optional) renames the channels in file order, for a record
whose channels are not named in the 12-lead convention (a CinC 2017 strip names its one lead
"ECG"; `--leads I` scores it as lead I, the slot the cache builder gives it).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class RawRecord:
    signal: np.ndarray  # (samples, leads) float32, in the file's units
    lead_names: list[str]
    fs: float
    source: str


def read_wfdb(path: str | Path) -> RawRecord:
    import wfdb

    path = Path(path)
    stem = path.with_suffix("") if path.suffix.lower() in (".hea", ".dat", ".mat") else path
    record = wfdb.rdrecord(str(stem))
    if record.p_signal is None:
        raise ValueError(f"{stem}: the record has no physical signal")
    return RawRecord(
        np.asarray(record.p_signal, dtype=np.float32),
        list(record.sig_name),
        float(record.fs),
        str(stem),
    )


def read_csv(path: str | Path, fs: float | None) -> RawRecord:
    if not fs:
        raise ValueError("a CSV record needs its sampling rate (--fs)")
    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError(f"{path}: no samples")
    values = frame.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    return RawRecord(values, [str(c).strip() for c in frame.columns], float(fs), str(path))


def read_npy(path: str | Path, fs: float | None, leads: list[str] | None) -> RawRecord:
    if not fs or not leads:
        raise ValueError(
            "a .npy record needs its sampling rate (--fs) and its lead names (--leads)"
        )
    values = np.load(path, allow_pickle=False).astype(np.float32)
    if values.ndim != 2 or values.shape[1] != len(leads):
        raise ValueError(
            f"{path}: expected (samples, {len(leads)}) for leads {leads}, got {values.shape}"
        )
    return RawRecord(values, list(leads), float(fs), str(path))


def read_record(
    path: str | Path, fs: float | None = None, leads: list[str] | None = None
) -> RawRecord:
    suffix = Path(path).suffix.lower()
    if suffix == ".npy":
        return read_npy(path, fs, leads)
    record = read_csv(path, fs) if suffix == ".csv" else read_wfdb(path)
    if leads:
        if len(leads) != record.signal.shape[1]:
            raise ValueError(
                f"{path}: --leads names {len(leads)} leads but the record has "
                f"{record.signal.shape[1]} channels ({', '.join(record.lead_names)})"
            )
        record.lead_names = list(leads)
    return record
