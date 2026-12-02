"""Cache builders for the WFDB-format sources: SNOMED-coded folders, PTB-XL and CinC 2017.

- `build_wfdb_cache`: Challenge 2021 folders (CPSC 2018, CPSC 2018 extra, Georgia, INCART) and the
  Chapman-Shaoxing/Ningbo release. Each record is a `.hea` header plus a signal file, with SNOMED-CT
  codes in a `# Dx:` header comment. Every class is known.
- `build_ptbxl_cache`: PTB-XL 1.0.3 from `ptbxl_database.csv`, `scp_statements.csv` and
  `records500/`. Records with no positive label are dropped by default; patient ids go in `groups`.
- `build_cinc2017_cache`: PhysioNet/CinC 2017, single lead at 300 Hz, placed in the lead I slot.

Every record goes through `preprocess_ecg` (resample to 500 Hz, first 10 s, filters, z-score) and
is placed in the 12-lead order by lead name.
"""

from __future__ import annotations

import ast
import csv
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kardiosense_research.constants import CLASS_LABELS, N_SAMPLES
from kardiosense_research.data.cache_writer import (
    CACHE_LEADS,
    Sink,
    finite_or_skip,
    save_cache,
    spill_for,
)
from kardiosense_research.data.labels import (
    map_cinc2017_to_labels,
    map_ptbxl_scp_to_labels,
    map_snomed_codes_to_labels,
    ptbxl_superclass_lookup,
)
from kardiosense_research.data.preprocess import (
    normalize_lead_names,
    preprocess_ecg,
    select_leads_by_name,
)

CINC2017_FS = 300
CINC2017_LEAD = "I"  # the single AliveCor lead approximates lead I


@dataclass(frozen=True)
class WfdbRecord:
    """One decoded WFDB record, before lead selection and preprocessing."""

    record_id: str
    signal: np.ndarray  # (timesteps, n_leads), physical units
    lead_names: list[str]
    sampling_rate_hz: int
    dx_codes: list[str]


def parse_dx_codes(comments: list[str]) -> list[str]:
    """SNOMED-CT codes from a header's comments (`wfdb` strips the `#`: "Dx: 164889003,59118001")."""
    for comment in comments:
        if comment.startswith("Dx:"):
            raw_codes = comment[len("Dx:") :].strip()
            return [code.strip() for code in raw_codes.split(",") if code.strip()]
    return []


def iter_wfdb_directory(root_dir: str | Path) -> Iterator[WfdbRecord]:
    """Every record under `root_dir` (one per `.hea` file, sorted by path).

    A record that cannot be read is skipped with a printed message, so a few corrupt files do not
    stop a large source.
    """
    import wfdb

    for header_path in sorted(Path(root_dir).rglob("*.hea")):
        record_path = header_path.with_suffix("")
        try:
            record = wfdb.rdrecord(str(record_path))
        except Exception as error:  # real-world WFDB files vary; log and skip
            print(f"[skip] {record_path}: {error}")
            continue
        yield WfdbRecord(
            record_id=header_path.stem,
            signal=record.p_signal.astype(np.float32),
            lead_names=normalize_lead_names(list(record.sig_name)),
            sampling_rate_hz=int(record.fs),
            dx_codes=parse_dx_codes(record.comments),
        )


def build_wfdb_cache(
    root_dir: str | Path,
    out_path: str | Path,
    source: str,
    class_labels: tuple[str, ...] = CLASS_LABELS,
    progress_every: int = 1000,
) -> Path:
    """A SNOMED-coded WFDB folder as one cache named `source`."""
    n_max = sum(1 for _ in Path(root_dir).rglob("*.hea"))
    sink = Sink(n_max, len(class_labels), spill_path=spill_for(out_path))
    start = time.time()
    for i, record in enumerate(iter_wfdb_directory(root_dir)):
        try:
            cleaned = preprocess_ecg(record.signal, source_fs=record.sampling_rate_hz)
            signal, mask = select_leads_by_name(cleaned, record.lead_names, list(CACHE_LEADS))
        except Exception as error:  # keep going through a large source
            print(f"[skip] {record.record_id}: {error}")
            sink.skip("error")
            continue
        if not finite_or_skip(sink, signal, record.record_id):
            continue
        labels, known = map_snomed_codes_to_labels(record.dx_codes, class_labels=class_labels)
        sink.add(signal, mask, labels, known, record.record_id)
        if (i + 1) % progress_every == 0:
            print(f"[{i + 1:,}] {time.time() - start:.0f}s", flush=True)
    return save_cache(out_path, sink, source=source, class_labels=class_labels)


def read_csv_rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_ptbxl_cache(
    ptbxl_dir: str | Path,
    out_path: str | Path,
    class_labels: tuple[str, ...] = CLASS_LABELS,
    keep_unlabelled: bool = False,
    progress_every: int = 1000,
) -> Path:
    """PTB-XL at 500 Hz. Records with no positive label are dropped unless `keep_unlabelled`
    (they mostly carry low-likelihood statements, neither confirmed normal nor abnormal)."""
    import wfdb

    ptbxl_dir = Path(ptbxl_dir)
    scp_rows = {
        row[""] if "" in row else row.get("Unnamed: 0", row.get("scp_code")): row
        for row in read_csv_rows(ptbxl_dir / "scp_statements.csv")
    }
    superclass_of = ptbxl_superclass_lookup(scp_rows)
    db = read_csv_rows(ptbxl_dir / "ptbxl_database.csv")
    sink = Sink(len(db), len(class_labels), spill_path=spill_for(out_path))
    start = time.time()
    for i, row in enumerate(db):
        scp_codes = ast.literal_eval(row["scp_codes"])
        labels, known = map_ptbxl_scp_to_labels(scp_codes, superclass_of, class_labels=class_labels)
        if labels.sum() == 0 and not keep_unlabelled:
            sink.skip("no_positive_label")
            continue
        try:
            record = wfdb.rdrecord(str(ptbxl_dir / row["filename_hr"]))
            lead_names = normalize_lead_names(list(record.sig_name))
            cleaned = preprocess_ecg(record.p_signal.astype(np.float32), source_fs=int(record.fs))
            signal, mask = select_leads_by_name(cleaned, lead_names, list(CACHE_LEADS))
        except Exception as error:
            print(f"[skip] ecg_id {row['ecg_id']}: {error}")
            sink.skip("error")
            continue
        if not finite_or_skip(sink, signal, row["ecg_id"]):
            continue
        # patient_id is a float in the CSV ("15709.0"); normalise so one patient is one string.
        group = str(int(float(row["patient_id"])))
        sink.add(signal, mask, labels, known, row["ecg_id"], group=group)
        if (i + 1) % progress_every == 0:
            print(f"[{i + 1:,}] {time.time() - start:.0f}s", flush=True)
    return save_cache(out_path, sink, source="ptbxl", class_labels=class_labels)


def build_cinc2017_cache(
    root_dir: str | Path,
    out_path: str | Path,
    class_labels: tuple[str, ...] = CLASS_LABELS,
) -> Path:
    """PhysioNet/CinC 2017: `.mat` files (key `val`, ADC units, 1000 per mV) and REFERENCE-v3.csv.

    The first 10 s of each recording go in the lead I slot; every other lead is masked out.
    """
    from scipy.io import loadmat

    root_dir = Path(root_dir)
    ref = {}
    for candidate in ("REFERENCE-v3.csv", "REFERENCE.csv"):
        if (root_dir / candidate).exists():
            with open(root_dir / candidate, newline="") as f:
                ref = {r[0]: r[1] for r in csv.reader(f) if r}
            break
    mats = sorted(root_dir.rglob("A*.mat"))
    sink = Sink(len(mats), len(class_labels), spill_path=spill_for(out_path))
    lead_slot = list(CACHE_LEADS).index(CINC2017_LEAD)
    for path in mats:
        rid = path.stem
        if rid not in ref:
            sink.skip("no_reference")
            continue
        raw = np.asarray(loadmat(path)["val"], dtype=np.float32).reshape(-1) / 1000.0  # ADC to mV
        cleaned = preprocess_ecg(raw[:, None], source_fs=CINC2017_FS)  # (5000, 1)
        signal = np.zeros((N_SAMPLES, len(CACHE_LEADS)), dtype=np.float32)
        signal[:, lead_slot] = cleaned[:, 0]
        mask = np.zeros(len(CACHE_LEADS), dtype=np.float32)
        mask[lead_slot] = 1.0
        if not finite_or_skip(sink, signal, rid):
            continue
        labels, known = map_cinc2017_to_labels(ref[rid], class_labels=class_labels)
        sink.add(signal, mask, labels, known, rid)
    return save_cache(out_path, sink, source="cinc2017", class_labels=class_labels)
