"""Cache builders for the HDF5-format sources: CODE-15 %, SaMi-Trop, CODE-test and SPH.

- CODE-15 % (Zenodo 4916206): `exams.csv` plus 18 parts `exams_partN.hdf5` (shipped zipped). Built
  as six shard caches `code15_s1` to `code15_s6`, three parts each. Rows are joined on the HDF5
  `exam_id`, never by position. Exams whose waveform matches a CODE-test tracing are dropped.
- SaMi-Trop (Zenodo 4905618): `exams.hdf5`; CARDIOMYOPATHY positive, everything else unknown.
- CODE-test (Zenodo 3765780): `ecg_tracings.hdf5` plus `annotations/gold_standard.csv`; held out.
- SPH (figshare collection 5779802): `metadata.csv` plus `records/<ECG_ID>.h5`; held out.

Units: CODE-15 % is stored in mV; SaMi-Trop and CODE-test in units of 1e-4 V (scaled by 0.1);
SPH in mV as (12, N). The per-lead z-score removes the scale either way.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import shutil
import time
import zipfile
from pathlib import Path

import numpy as np

from kardiosense_research.constants import CLASS_LABELS
from kardiosense_research.data.build_wfdb import read_csv_rows
from kardiosense_research.data.cache_writer import (
    CACHE_LEADS,
    FLAT_LEAD_STD,
    Sink,
    finite_or_skip,
    save_cache,
    scratch_dir,
    spill_for,
)
from kardiosense_research.data.labels import (
    map_code15_flags_to_labels,
    map_code_test_flags_to_labels,
    map_samitrop_to_labels,
    map_sph_aha_to_labels,
)
from kardiosense_research.data.preprocess import preprocess_ecg, select_leads_by_name

HDF5_LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
CODE15_FS = 400
CODE15_SCALE_TO_MV = 1.0
CODE15_N_PARTS = 18
CODE_TEST_FS = 400
CODE_TEST_SCALE_TO_MV = 0.1
SAMITROP_FS = 400
SAMITROP_SCALE_TO_MV = 0.1
SPH_FS = 500
SPH_SCALE_TO_MV = 1.0


def waveform_fingerprint(tracing: np.ndarray, lead_index: int = 1, stride: int = 8) -> str:
    """Scale-invariant fingerprint of one tracing (lead II): z-normalise, subsample, round, hash.

    The same samples under a different unit scale (CODE-test's 1e-4 V against CODE-15 %'s mV)
    hash the same.
    """
    x = np.asarray(tracing[:, lead_index], dtype=np.float64)
    sd = x.std()
    if sd < 1e-9:
        return "flat"
    z = np.round((x - x.mean()) / sd, 2)[::stride]
    return hashlib.sha1(z.tobytes()).hexdigest()  # noqa: S324 - a fingerprint, not security


def code_test_fingerprints(code_test_hdf5: str | Path) -> set[str]:
    import h5py

    with h5py.File(code_test_hdf5, "r") as f:
        tracings = f["tracings"]
        return {waveform_fingerprint(tracings[i]) for i in range(tracings.shape[0])}


@contextlib.contextmanager
def code15_part(code15_dir: Path, part: str):
    """Path to one CODE-15 % HDF5 part, or None if it is absent.

    An extracted part is used as it is. Otherwise its zip is unpacked to scratch for the duration
    of the block and deleted after, so the full 46 GB never has to exist uncompressed.
    """
    extracted = code15_dir / part
    if extracted.exists():
        yield extracted
        return
    archive = code15_dir / (Path(part).stem + ".zip")
    if not archive.exists():
        yield None
        return
    scratch = scratch_dir() / f"code15_{Path(part).stem}"
    scratch.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(archive) as z:
            member = next(n for n in z.namelist() if n.endswith(".hdf5"))
            target = Path(z.extract(member, scratch))
        yield target
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def build_code15_cache(
    code15_dir: str | Path,
    out_path: str | Path,
    class_labels: tuple[str, ...] = CLASS_LABELS,
    code_test_hdf5: str | Path | None = None,
    parts: tuple[int, ...] | None = None,
    source_name: str = "code15",
    progress_every: int = 5000,
) -> Path:
    """CODE-15 % exams from the listed `parts` (all parts when None) as one cache.

    Shards keep the real patient id in `groups` and record `group_namespace` "code15", so the
    training split keeps a patient together even when their exams sit in two shards. A lead that is
    all zeros after preprocessing is marked absent; a wholly blank exam is skipped.
    """
    import h5py

    code15_dir = Path(code15_dir)
    exams = read_csv_rows(code15_dir / "exams.csv")
    for row in exams:
        for col in ("1dAVb", "RBBB", "LBBB", "SB", "ST", "AF", "normal_ecg"):
            row[col] = str(row[col]).strip().lower() == "true"
    if parts is not None:
        wanted_files = {f"exams_part{i}.hdf5" for i in parts}
        exams = [row for row in exams if row["trace_file"] in wanted_files]

    excluded = code_test_fingerprints(code_test_hdf5) if code_test_hdf5 else set()
    by_part: dict[str, dict[str, dict]] = {}
    for row in exams:
        by_part.setdefault(row["trace_file"], {})[row["exam_id"]] = row

    sink = Sink(len(exams), len(class_labels), spill_path=spill_for(out_path))
    start, done, flat_lead_records = time.time(), 0, 0
    for part, wanted in sorted(by_part.items()):
        with code15_part(code15_dir, part) as part_path:
            if part_path is None:
                print(f"[missing] {part} (no .hdf5 or .zip): {len(wanted):,} exams skipped")
                sink.skip("missing_part", len(wanted))
                continue
            with h5py.File(part_path, "r") as f:
                ids = f["exam_id"][:].astype(str)
                tracings = f["tracings"]
                for pos in np.flatnonzero(np.isin(ids, list(wanted))):
                    row = wanted[ids[pos]]
                    raw = tracings[pos]  # (4096, 12) float32 mV
                    if excluded and waveform_fingerprint(raw) in excluded:
                        sink.skip("code_test_duplicate")
                        continue
                    raw_mv = np.asarray(raw, dtype=np.float32) * CODE15_SCALE_TO_MV
                    cleaned = preprocess_ecg(raw_mv, source_fs=CODE15_FS)
                    signal, mask = select_leads_by_name(cleaned, HDF5_LEAD_NAMES, list(CACHE_LEADS))
                    if not finite_or_skip(sink, signal, row["exam_id"]):
                        continue
                    # Some leads arrive as all zeros; matched by name they would count as present.
                    flat = (mask > 0) & (signal.std(axis=0) < FLAT_LEAD_STD)
                    if flat.any():
                        mask[flat] = 0.0
                        flat_lead_records += 1
                    if not mask.any():  # a wholly blank exam carries a label but no signal
                        sink.skip("blank_recording")
                        continue
                    labels, known = map_code15_flags_to_labels(row, class_labels=class_labels)
                    sink.add(signal, mask, labels, known, row["exam_id"], group=row["patient_id"])
                    done += 1
                    if done % progress_every == 0:
                        print(f"[{done:,}] {time.time() - start:.0f}s", flush=True)
    extra = {
        "group_namespace": "code15",
        "parts": list(parts) if parts is not None else "all",
        "code_test_dedup": bool(code_test_hdf5),
        "records_with_a_flat_lead_marked_absent": flat_lead_records,
    }
    return save_cache(
        out_path, sink, source=source_name, class_labels=class_labels, extra_meta=extra
    )


def code15_shard_plan(parts_per_shard: int = 3) -> list[tuple[str, tuple[int, ...]]]:
    """[("code15_s1", (0, 1, 2)), ..., ("code15_s6", (15, 16, 17))] for three parts per shard."""
    plan = []
    for first in range(0, CODE15_N_PARTS, parts_per_shard):
        parts = tuple(range(first, min(first + parts_per_shard, CODE15_N_PARTS)))
        plan.append((f"code15_s{len(plan) + 1}", parts))
    return plan


def build_code15_shards(
    code15_dir, out_dir, code_test_hdf5, shards=None, parts_per_shard: int = 3
) -> list[Path]:
    """Build the CODE-15 % shard caches; a shard whose cache and sidecar exist is skipped."""
    out_dir = Path(out_dir)
    written = []
    for name, parts in code15_shard_plan(parts_per_shard):
        if shards is not None and name not in shards:
            continue
        npz, sidecar = out_dir / f"{name}.npz", out_dir / f"{name}.json"
        if npz.exists() and sidecar.exists():
            print(f"[skip] {name} already built")
            written.append(npz)
            continue
        print(f"[shard] {name}: parts {parts[0]}-{parts[-1]}", flush=True)
        build_code15_cache(
            code15_dir, npz, code_test_hdf5=code_test_hdf5, parts=parts, source_name=name
        )
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
        print(f"[done] {name}: {meta['n_records']:,} records, skipped {meta.get('skipped')}")
        written.append(npz)
    return written


def build_samitrop_cache(
    samitrop_dir: str | Path,
    out_path: str | Path,
    class_labels: tuple[str, ...] = CLASS_LABELS,
    progress_every: int = 500,
) -> Path:
    """SaMi-Trop from `exams.hdf5` (and `exams.csv` for ids when the HDF5 has none)."""
    import h5py

    samitrop_dir = Path(samitrop_dir)
    exam_ids: list[str] = []
    csv_path = samitrop_dir / "exams.csv"
    if csv_path.exists():
        exam_ids = [row["exam_id"] for row in read_csv_rows(csv_path)]
    labels, known = map_samitrop_to_labels(class_labels=class_labels)
    with h5py.File(samitrop_dir / "exams.hdf5", "r") as f:
        tracings = f["tracings"]
        n = tracings.shape[0]
        if "exam_id" in f:
            ids = f["exam_id"][:].astype(str).tolist()
        else:
            ids = exam_ids[:n] or [str(i) for i in range(n)]
        sink = Sink(n, len(class_labels), spill_path=spill_for(out_path))
        start = time.time()
        for i in range(n):
            raw_mv = np.asarray(tracings[i], dtype=np.float32) * SAMITROP_SCALE_TO_MV
            cleaned = preprocess_ecg(raw_mv, source_fs=SAMITROP_FS)
            signal, mask = select_leads_by_name(cleaned, HDF5_LEAD_NAMES, list(CACHE_LEADS))
            rid = ids[i] if i < len(ids) else str(i)
            if not finite_or_skip(sink, signal, rid):
                continue
            sink.add(signal, mask, labels, known, rid)
            if (i + 1) % progress_every == 0:
                print(f"[{i + 1:,}/{n:,}] {time.time() - start:.0f}s", flush=True)
    return save_cache(out_path, sink, source="samitrop", class_labels=class_labels)


def build_code_test_cache(
    code_test_dir: str | Path,
    out_path: str | Path,
    class_labels: tuple[str, ...] = CLASS_LABELS,
    annotator: str = "gold_standard",
) -> Path:
    """CODE-test (827 records), held out. Only AFIB and CD are known. Tracings and annotation
    rows are aligned by row order; the release carries no exam ids."""
    import h5py

    code_test_dir = Path(code_test_dir)
    rows = read_csv_rows(code_test_dir / "annotations" / f"{annotator}.csv")
    for row in rows:
        for col in ("1dAVb", "RBBB", "LBBB", "SB", "ST", "AF"):
            row[col] = str(row.get(col, "0")).strip().lower() in {"1", "true", "yes"}
    with h5py.File(code_test_dir / "ecg_tracings.hdf5", "r") as f:
        tracings = f["tracings"]
        n = tracings.shape[0]
        if n != len(rows):
            raise ValueError(f"{n} tracings but {len(rows)} annotation rows; they are row-aligned")
        sink = Sink(n, len(class_labels), spill_path=spill_for(out_path))
        for i in range(n):
            raw_mv = np.asarray(tracings[i], dtype=np.float32) * CODE_TEST_SCALE_TO_MV
            cleaned = preprocess_ecg(raw_mv, source_fs=CODE_TEST_FS)
            signal, mask = select_leads_by_name(cleaned, HDF5_LEAD_NAMES, list(CACHE_LEADS))
            rid = f"code_test_{i:04d}"
            if not finite_or_skip(sink, signal, rid):
                continue
            labels, known = map_code_test_flags_to_labels(rows[i], class_labels=class_labels)
            sink.add(signal, mask, labels, known, rid)
    return save_cache(
        out_path,
        sink,
        source="code_test",
        class_labels=class_labels,
        extra_meta={"annotator": annotator, "held_out": True},
    )


def build_sph_cache(
    sph_dir: str | Path,
    out_path: str | Path,
    class_labels: tuple[str, ...] = CLASS_LABELS,
    keep_unlabelled: bool = True,
    progress_every: int = 2000,
) -> Path:
    """SPH from `metadata.csv` and `records/<ECG_ID>.h5` (dataset `ecg`, (12, N) mV at 500 Hz).

    Files are found by the metadata row's ECG id, never by position. Records whose statements map
    to no class stay as all-negative known rows by default (`keep_unlabelled=True`), since the
    annotators recorded every statement. `Patient_ID` goes into `groups`. An all-zero lead is
    marked absent; a wholly blank record is skipped.
    """
    import h5py

    sph_dir = Path(sph_dir)
    rows = read_csv_rows(sph_dir / "metadata.csv")
    sink = Sink(len(rows), len(class_labels), spill_path=spill_for(out_path))
    start, flat_lead_records = time.time(), 0
    for i, row in enumerate(rows):
        ecg_id = row["ECG_ID"].strip()
        labels, known = map_sph_aha_to_labels(row["AHA_Code"], class_labels=class_labels)
        if labels.sum() == 0 and not keep_unlabelled:
            sink.skip("no_positive_label")
            continue
        path = sph_dir / "records" / f"{ecg_id}.h5"
        if not path.exists():
            print(f"[missing] {ecg_id}")
            sink.skip("missing_record")
            continue
        try:
            with h5py.File(path, "r") as f:
                raw = np.asarray(f["ecg"][()], dtype=np.float32).T * SPH_SCALE_TO_MV  # (N, 12)
            if raw.ndim != 2 or raw.shape[1] != len(HDF5_LEAD_NAMES):
                raise ValueError(f"unexpected shape {raw.shape}")
            cleaned = preprocess_ecg(raw, source_fs=SPH_FS)
            signal, mask = select_leads_by_name(cleaned, HDF5_LEAD_NAMES, list(CACHE_LEADS))
        except Exception as error:
            print(f"[skip] {ecg_id}: {error}")
            sink.skip("error")
            continue
        if not finite_or_skip(sink, signal, ecg_id):
            continue
        flat = (mask > 0) & (signal.std(axis=0) < FLAT_LEAD_STD)
        if flat.any():
            mask[flat] = 0.0
            flat_lead_records += 1
        if not mask.any():
            sink.skip("blank_recording")
            continue
        sink.add(signal, mask, labels, known, ecg_id, group=row["Patient_ID"].strip())
        if (i + 1) % progress_every == 0:
            print(f"[{i + 1:,}] {time.time() - start:.0f}s", flush=True)
    extra = {
        "group_namespace": "sph",
        "keep_unlabelled": keep_unlabelled,
        "records_with_a_flat_lead_marked_absent": flat_lead_records,
    }
    return save_cache(out_path, sink, source="sph", class_labels=class_labels, extra_meta=extra)
