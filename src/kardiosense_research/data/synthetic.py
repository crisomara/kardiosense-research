"""Small synthetic data for the smoke run and the tests. Nothing here comes from a real person.

`write_synthetic_caches` writes caches in the cache-v3.1 format (`save_cache`) with the same shape
of label coverage as the run-4 pool: a patient-grouped source labelling every class, two CODE-15 %
style shards that share a patient namespace and label NORM, AFIB and CD only, a single-lead AFIB
source, a source that labels only the masked cardiomyopathy class, and two held-out sources that
label every class. Signals are generated beats with class-dependent changes, run through the same
`preprocess_ecg` as the real caches. `synthetic_cohort` builds an NHANES-shaped frame for the
structured fit. `write_wfdb_record` and `write_csv_record` write raw records for `predict`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from kardiosense_research.constants import (
    CACHE_FORMAT_VERSION,
    CLASS_LABELS,
    CROSSWALK_VERSION,
    LEAD_NAMES,
    N_CLASSES,
    N_LEADS,
    N_SAMPLES,
)
from kardiosense_research.data.preprocess import preprocess_ecg

ALL_KNOWN = tuple(CLASS_LABELS)
CODE15_KNOWN = ("NORM", "AFIB", "CD")

# name: (n records, records per patient (0 = no groups), known classes, group_namespace)
SMOKE_SOURCES = {
    "ptbxl": (96, 3, ALL_KNOWN, None),
    "code15_s1": (72, 2, CODE15_KNOWN, "code15"),
    "code15_s2": (72, 2, CODE15_KNOWN, "code15"),
    "cinc2017": (40, 0, ("AFIB",), None),
    "samitrop": (16, 0, ("CARDIOMYOPATHY",), None),
    "georgia": (120, 0, ALL_KNOWN, None),
    "sph": (120, 2, ALL_KNOWN, None),
}
SMOKE_TRAIN = ["ptbxl", "code15_s1", "code15_s2", "cinc2017", "samitrop"]
SMOKE_HELDOUT = ["georgia", "sph"]


def synthetic_ecg(
    labels: dict[str, int], rng: np.random.Generator, fs: int = 500, seconds: float = 10.0
) -> np.ndarray:
    """A raw (samples, 12) signal in mV: Gaussian beats, with AFIB as irregular rhythm, MI as inverted
    anterior QRS, STTC as inverted T waves, CD as wide QRS and HYP as tall lateral QRS."""
    n = int(fs * seconds)
    t = np.arange(n) / fs
    rr = 60.0 / rng.uniform(55, 95)
    beats, now = [], rng.uniform(0, rr)
    while now < seconds:
        beats.append(now)
        now += rr * (rng.uniform(0.6, 1.4) if labels.get("AFIB") else rng.uniform(0.97, 1.03))
    qrs_width = 0.05 if labels.get("CD") else 0.02
    lead_gain = rng.uniform(0.6, 1.4, N_LEADS)
    t_sign = -1.0 if labels.get("STTC") else 1.0
    offset = t[None, :] - np.array(beats)[:, None]  # (beats, samples)
    qrs = np.exp(-(offset**2) / (2 * qrs_width**2)).sum(axis=0)
    t_wave = np.exp(-((offset - 0.3) ** 2) / (2 * 0.05**2)).sum(axis=0)
    p_wave = (
        0.0
        if labels.get("AFIB")
        else 0.12 * np.exp(-((offset + 0.16) ** 2) / (2 * 0.02**2)).sum(axis=0)
    )
    out = np.zeros((n, N_LEADS), dtype=np.float32)
    for k in range(N_LEADS):
        qrs_amp = lead_gain[k] * (-0.8 if labels.get("MI") and k in (6, 7, 8) else 1.0)
        if labels.get("HYP") and k in (10, 11):
            qrs_amp *= 2.5
        wave = p_wave + qrs_amp * qrs + t_sign * 0.25 * lead_gain[k] * t_wave
        if labels.get("AFIB"):
            wave += 0.05 * np.sin(2 * np.pi * rng.uniform(5, 7) * t + rng.uniform(0, 6.28))
        wave += 0.03 * rng.standard_normal(n) + 0.1 * np.sin(
            2 * np.pi * 0.25 * t + rng.uniform(0, 6.28)
        )
        out[:, k] = wave
    return out


def random_labels(rng: np.random.Generator) -> dict[str, int]:
    labels = dict.fromkeys(CLASS_LABELS, 0)
    for c, p in (
        ("MI", 0.3),
        ("AFIB", 0.3),
        ("STTC", 0.3),
        ("CD", 0.3),
        ("HYP", 0.3),
        ("CARDIOMYOPATHY", 0.1),
    ):
        labels[c] = int(rng.random() < p)
    labels["NORM"] = int(not any(labels[c] for c in CLASS_LABELS if c != "NORM"))
    return labels


def save_cache(path, X, mask, Y, known, ids, source, groups=None, extra_meta=None) -> Path:
    """Write `<path>` (uncompressed npz) and its `.json` sidecar in the cache-v3.1 format."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "X": X.astype(np.float16),
        "mask": mask.astype(np.float32),
        "Y": Y.astype(np.float32),
        "Y_known": known.astype(np.float32),
        "ids": np.array(ids, dtype=str),
    }
    if groups is not None:
        arrays["groups"] = np.array(groups, dtype=str)
    np.savez(path, **arrays)
    n = len(ids)
    meta = {
        "cache_format": CACHE_FORMAT_VERSION,
        "label_crosswalk_version": CROSSWALK_VERSION,
        "source": source,
        "n_records": int(n),
        "n_samples": int(N_SAMPLES),
        "lead_names": list(LEAD_NAMES),
        "class_labels": list(CLASS_LABELS),
        "positives_per_class": {c: int(Y[:, i].sum()) for i, c in enumerate(CLASS_LABELS)},
        "known_per_class": {c: int(known[:, i].sum()) for i, c in enumerate(CLASS_LABELS)},
        "records_with_no_positive": int((Y.sum(axis=1) == 0).sum()),
        "n_patients": int(len(set(groups))) if groups is not None else None,
        "leads_present_mean": [float(v) for v in mask.mean(axis=0)] if n else [],
        "skipped": {},
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **(extra_meta or {}),
    }
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return path


def write_synthetic_cache(
    path, source, n, per_patient, known_classes, group_namespace=None, seed=0
) -> Path:
    rng = np.random.default_rng(seed)
    X = np.zeros((n, N_SAMPLES, N_LEADS), dtype=np.float16)
    mask = np.ones((n, N_LEADS), dtype=np.float32)
    Y = np.zeros((n, N_CLASSES), dtype=np.float32)
    known_row = np.array(
        [1.0 if c in known_classes else 0.0 for c in CLASS_LABELS], dtype=np.float32
    )
    single_lead = known_classes == ("AFIB",)
    for i in range(n):
        labels = random_labels(rng)
        raw = synthetic_ecg(labels, rng)
        clean = preprocess_ecg(raw, source_fs=500)
        if single_lead:  # a one-lead rhythm source fills only lead I
            clean[:, 1:] = 0.0
            mask[i, 1:] = 0.0
        elif i % 7 == 3:  # some records miss a chest lead
            lead = 6 + int(rng.integers(0, 6))
            clean[:, lead] = 0.0
            mask[i, lead] = 0.0
        if group_namespace and i % 5 == 0:  # flat padding at both ends, as some sources carry
            clean[:200] = clean[200]
            clean[-150:] = clean[-151]
        X[i] = clean.astype(np.float16)
        Y[i] = [labels[c] if c in known_classes else 0 for c in CLASS_LABELS]
    known = np.tile(known_row, (n, 1))
    ids = [f"{source}-{i:05d}" for i in range(n)]
    groups = (
        [f"{group_namespace or source}-p{i // per_patient:05d}" for i in range(n)]
        if per_patient
        else None
    )
    extra = {"synthetic": True}
    if group_namespace:
        extra["group_namespace"] = group_namespace
    return save_cache(path, X, mask, Y, known, ids, source, groups=groups, extra_meta=extra)


def write_synthetic_caches(cache_dir, sources=None, seed=0) -> dict[str, Path]:
    """Write every source in `sources` (default `SMOKE_SOURCES`) as `<cache_dir>/<name>.npz`."""
    sources = SMOKE_SOURCES if sources is None else sources
    out = {}
    for k, (name, (n, per_patient, known_classes, namespace)) in enumerate(sources.items()):
        out[name] = write_synthetic_cache(
            Path(cache_dir) / f"{name}.npz",
            name,
            n,
            per_patient,
            tuple(known_classes),
            namespace,
            seed=seed + 101 * k,
        )
    return out


def write_wfdb_record(directory, name, labels=None, seed=0, fs=500, lead_names=LEAD_NAMES) -> Path:
    """A raw 10 s WFDB record (mV) for `predict`; returns the record path without extension."""
    import wfdb

    rng = np.random.default_rng(seed)
    raw = synthetic_ecg(labels or {"NORM": 1}, rng, fs=fs)
    keep = [LEAD_NAMES.index(n) for n in lead_names]
    Path(directory).mkdir(parents=True, exist_ok=True)
    wfdb.wrsamp(
        name,
        fs=fs,
        units=["mV"] * len(keep),
        sig_name=list(lead_names),
        p_signal=raw[:, keep].astype(np.float64),
        fmt=["16"] * len(keep),
        write_dir=str(directory),
    )
    return Path(directory) / name


def write_csv_record(path, labels=None, seed=0, fs=500, lead_names=LEAD_NAMES) -> Path:
    """A raw CSV record: a header row of lead names, one row per sample (mV)."""
    rng = np.random.default_rng(seed)
    raw = synthetic_ecg(labels or {"NORM": 1}, rng, fs=fs)
    keep = [LEAD_NAMES.index(n) for n in lead_names]
    frame = pd.DataFrame(raw[:, keep], columns=list(lead_names))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, float_format="%.5f")
    return Path(path)


def synthetic_cohort(n: int = 6000, seed: int = 0) -> pd.DataFrame:
    """An NHANES-shaped cohort with the columns `label_at_horizon` and the structured fit read."""
    rng = np.random.default_rng(seed)
    age = rng.integers(30, 80, n).astype(float)
    sex = (rng.random(n) < 0.48).astype(float)
    sbp = np.clip(rng.normal(118 + 0.5 * (age - 30), 15), 80, 230)
    dbp = np.clip(rng.normal(72 + 0.1 * (age - 30), 10), 40, 130)
    bmi = np.clip(rng.normal(28, 5), 15, 60)
    ever = (rng.random(n) < 0.45).astype(float)
    current = ever * (rng.random(n) < 0.5)
    diabetes = (rng.random(n) < 0.08 + 0.002 * (age - 30)).astype(float)
    prevalent = (rng.random(n) < 0.05 + 0.003 * (age - 30)).astype(int)
    z = (
        -9.0
        + 0.085 * age
        + 0.4 * sex
        + 0.015 * (sbp - 120)
        + 0.6 * current
        + 0.7 * diabetes
        + 1.0 * prevalent
    )
    died_cvd = rng.random(n) < 1 / (1 + np.exp(-z))
    died_other = ~died_cvd & (rng.random(n) < 0.05 + 0.002 * (age - 30))
    cycles = np.array(
        ["1999_2000", "2001_2002", "2003_2004", "2005_2006", "2007_2008", "2009_2010"]
    )[rng.integers(0, 6, n)]
    max_follow = np.where(cycles == "2009_2010", 115, 200)
    death_month = rng.integers(1, 200, n)
    mortstat = (died_cvd | died_other) & (death_month <= max_follow)
    permth = np.where(mortstat, death_month, max_follow).astype(float)
    return pd.DataFrame(
        {
            "seqn": np.arange(10_000, 10_000 + n),
            "cycle": cycles,
            "age": age,
            "sex": sex,
            "systolic_bp": sbp,
            "diastolic_bp": dbp,
            "bmi": bmi,
            "smoking_current": current,
            "smoking_ever": ever,
            "diabetes": diabetes,
            "prevalent_cvd": prevalent,
            "mortstat": mortstat.astype(float),
            "ucod_leading": np.where(died_cvd & mortstat, 1.0, 10.0),
            "cvd_death": died_cvd & mortstat,
            "permth_exm": permth,
            "eligstat": 1.0,
        }
    )
