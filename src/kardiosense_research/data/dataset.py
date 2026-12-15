"""Training and evaluation datasets over v3.1 caches, with the run-4 load-time rules and lead masking.

A cache is `<source>.npz` (uncompressed: `X` (n, 5000, 12) float16, `mask` (n, 12), `Y` and `Y_known`
(n, 7) float32, `ids`, optional `groups` patient ids) plus a `<source>.json` sidecar. `X` stays a
memory map; a record is converted to float32 one at a time, so no source is ever read whole.

Load-time label rules, applied to every cache this module opens (training, validation, held out):

- the sidecar must say crosswalk "v3.1" and the class order of `CLASS_LABELS`;
- CODE-15 % NORM rule `mask_unexplained`: a CODE-15 % record that is neither normal_ecg nor AFIB nor
  CD has NORM unknown, not negative (its abnormality is real but the release does not name it);
- cardiomyopathy rule `mask`: the CARDIOMYOPATHY column is unknown for every record, so that head is
  never trained and never scored.

Per record, in this order: float16 to float32; a lead with standard deviation below 1e-3 is marked
absent and zeroed; flat runs at either end are set to 0; (training only) edge blanking; (training
only) lead dropout; transpose to (12, 5000).
"""

from __future__ import annotations

import json
import re
import struct
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from kardiosense_research.constants import (
    CLASS_LABELS,
    CROSSWALK_VERSION,
    LEAD_NAMES,
    MASKED_CLASS,
    N_LEADS,
)
from kardiosense_research.data.preprocess import FLAT_LEAD_STD, neutralise_flat_edges


def memmap_npz_member(path, name):
    """Memory-map one array out of an uncompressed .npz, without reading it into RAM."""
    path = Path(path)
    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo(f"{name}.npy")
        if info.compress_type != zipfile.ZIP_STORED:
            raise ValueError(f"{path}:{name} is compressed and cannot be mapped")
        with open(path, "rb") as handle:
            handle.seek(info.header_offset)
            local = handle.read(30)
            if local[:4] != b"PK\x03\x04":
                raise ValueError(f"{path}: no local header for {name}")
            name_len, extra_len = struct.unpack("<HH", local[26:30])
            handle.seek(info.header_offset + 30 + name_len + extra_len)
            version = np.lib.format.read_magic(handle)
            shape, fortran_order, dtype = np.lib.format._read_array_header(handle, version)
            start = handle.tell()
    return np.memmap(
        path, dtype=dtype, mode="r", offset=start, shape=shape, order="F" if fortran_order else "C"
    )


def code15_unexplained(Y):
    """CODE-15 % rows that are neither normal_ecg nor AFIB nor CD."""
    norm, afib, cd = (CLASS_LABELS.index(c) for c in ("NORM", "AFIB", "CD"))
    return (Y[:, norm] == 0) & (Y[:, afib] == 0) & (Y[:, cd] == 0)


def code15_norm_rule(Y, known):
    """NORM unknown, not negative, for a CODE-15 % record that is neither normal_ecg nor AFIB nor CD."""
    known = np.array(known, dtype=np.float32, copy=True)
    known[code15_unexplained(Y), CLASS_LABELS.index("NORM")] = 0.0
    return known


def load_cache(path, mmap=True):
    """Load a v3.1 cache with the run-4 label rules, refusing one written under another crosswalk."""
    path = Path(path)
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if meta.get("label_crosswalk_version") != CROSSWALK_VERSION:
        raise ValueError(
            f"{path} was built under crosswalk {meta.get('label_crosswalk_version')!r}, "
            f"this package is {CROSSWALK_VERSION!r}: rebuild it"
        )
    if list(meta.get("class_labels", CLASS_LABELS)) != list(CLASS_LABELS):
        raise ValueError(
            f"{path} has class order {meta.get('class_labels')}, expected {list(CLASS_LABELS)}"
        )
    with np.load(path) as data:
        X = memmap_npz_member(path, "X") if mmap else data["X"]
        groups = data["groups"] if "groups" in data.files else None
        Y, known, mask, ids = data["Y"], data["Y_known"], data["mask"], data["ids"]
    is_code15 = str(meta.get("group_namespace") or meta.get("source", "")).startswith("code15")
    if is_code15:
        known = code15_norm_rule(Y, known)
    known = np.array(known, copy=True)
    known[:, CLASS_LABELS.index(MASKED_CLASS)] = 0
    return {
        "X": X,
        "mask": mask,
        "Y": Y,
        "Y_known": known,
        "ids": ids,
        "groups": groups,
        "meta": meta,
    }


def lead_indices(configuration):
    order = {name: i for i, name in enumerate(LEAD_NAMES)}
    return np.array([order[name] for name in configuration], dtype=np.int64)


def lead_mask_for(configuration):
    """(12,) float mask in `LEAD_NAMES` order, 1.0 for the leads of the configuration."""
    mask = torch.zeros(N_LEADS)
    mask[lead_indices(configuration)] = 1.0
    return mask


class LeadDropout:
    """Samples a lead configuration per record and zeroes the leads outside it.

    For `random_share` of records the configuration is a fresh random subset of 2 to 11 leads; the
    rest get one named configuration drawn by weight. It can only remove leads.
    """

    def __init__(self, configurations, weights, seed=0, random_share=0.15):
        names = [n for n in configurations if n in weights]
        if not names:
            raise ValueError("no configuration has a weight")
        total = sum(weights[n] for n in names)
        self.names = names
        self.probabilities = np.array([weights[n] / total for n in names], dtype=np.float64)
        self.indices = {n: lead_indices(configurations[n]) for n in names}
        self.random_share = float(random_share)
        self.rng = np.random.default_rng(seed)

    def __call__(self, sig, mask):  # sig (5000, 12), mask (12,)
        keep = np.zeros(N_LEADS, dtype=np.float32)
        if self.random_share > 0 and self.rng.random() < self.random_share:
            size = int(self.rng.integers(2, N_LEADS))  # 2 .. 11 leads
            keep[self.rng.choice(N_LEADS, size=size, replace=False)] = 1.0
        else:
            name = self.names[int(self.rng.choice(len(self.names), p=self.probabilities))]
            keep[self.indices[name]] = 1.0
        return sig * keep[None, :], mask * keep


class EdgeBlank:
    """Zero a random stretch of up to max_s seconds at each end, for a share p of training records."""

    def __init__(self, p=0.5, max_s=1.5, fs=500, seed=0):
        self.p = float(p)
        self.max_n = int(float(max_s) * fs)
        self.rng = np.random.default_rng(seed + 7919)

    def __call__(self, sig):
        if self.p <= 0 or self.max_n <= 0 or self.rng.random() >= self.p:
            return sig
        sig = sig.copy()
        head, tail = (int(v) for v in self.rng.integers(0, self.max_n + 1, size=2))
        if head:
            sig[:head] = 0.0
        if tail:
            sig[len(sig) - tail :] = 0.0
        return sig


class PooledCacheDataset(Dataset):
    """Several caches as one dataset. Items: (sig (12, 5000), mask (12,), y (7,), known (7,), source index)."""

    def __init__(
        self,
        cache_paths,
        indices=None,
        lead_dropout=None,
        edge_blank=None,
        flat_lead_mask=True,
        edge_fix=True,
    ):
        self.caches = [load_cache(p, mmap=True) for p in cache_paths]
        self.sources = [c["meta"]["source"] for c in self.caches]
        if indices is None:
            indices = [(s, i) for s, c in enumerate(self.caches) for i in range(len(c["Y"]))]
        self.indices = list(indices)
        self.lead_dropout = lead_dropout
        self.edge_blank = edge_blank
        self.flat_lead_mask = flat_lead_mask
        self.edge_fix = edge_fix

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        source, row = self.indices[item]
        cache = self.caches[source]
        sig = np.asarray(cache["X"][row], dtype=np.float32)  # (5000, 12), copied off the map
        mask = np.asarray(cache["mask"][row], dtype=np.float32)
        if self.flat_lead_mask:
            flat = sig.std(axis=0) < FLAT_LEAD_STD
            if flat.any():
                mask = mask * ~flat
                sig = sig * ~flat[None, :]
        if self.edge_fix:
            sig = neutralise_flat_edges(sig, mask)
        if self.edge_blank is not None:
            sig = self.edge_blank(sig)
        if self.lead_dropout is not None:
            sig, mask = self.lead_dropout(sig, mask)
        known = np.asarray(cache["Y_known"][row], dtype=np.float32)
        return (
            np.ascontiguousarray(sig.T),  # (12, 5000) for Conv1d
            mask,
            np.asarray(cache["Y"][row], dtype=np.float32),
            known,
            source,
        )

    def labels_and_known(self):
        Y = np.stack([self.caches[s]["Y"][r] for s, r in self.indices]).astype(np.float32)
        K = np.stack([self.caches[s]["Y_known"][r] for s, r in self.indices]).astype(np.float32)
        return Y, K


def split_indices(cache_paths, val_fraction=0.1, seed=42):
    """Per-source-family random split, so every family appears in both halves.

    A cache with a `groups` array (PTB-XL, CODE-15 %) is split by patient, so no patient is on both
    sides. Caches that share a `group_namespace` (the six CODE-15 % shards) are pooled first. One
    generator is consumed family by family in first-appearance order, so the order of
    `cache_paths` is part of the split.
    """
    rng = np.random.default_rng(seed)
    families, caches = {}, []
    for source, path in enumerate(cache_paths):
        cache = load_cache(path)
        meta = cache["meta"]
        family = meta.get("group_namespace") or meta.get("source") or Path(path).stem
        families.setdefault(family, []).append(source)
        caches.append((int(cache["Y"].shape[0]), cache["groups"]))
        del cache

    val_rows = set()
    for family, sources in families.items():
        have_groups = [caches[s][1] is not None for s in sources]
        if any(have_groups) and not all(have_groups):
            raise ValueError(f"{family}: some caches carry patient ids and some do not")
        n = sum(caches[s][0] for s in sources)
        cut = int(round(n * val_fraction))
        if not all(have_groups):
            flat = [(s, row) for s in sources for row in range(caches[s][0])]
            val_rows.update(flat[int(i)] for i in rng.permutation(n)[:cut])
            continue
        members = {}
        for s in sources:
            for row, group in enumerate(caches[s][1]):
                members.setdefault(str(group), []).append((s, row))
        patients = sorted(members)
        rng.shuffle(patients)
        taken = 0
        for patient in patients:
            if taken >= cut:
                break
            val_rows.update(members[patient])
            taken += len(members[patient])

    train, val = [], []
    for source, (n, _) in enumerate(caches):
        for row in range(n):
            (val if (source, row) in val_rows else train).append((source, row))
    return train, val


def source_family(name):
    """code15_s3 -> code15; any other source name is its own family."""
    return re.sub(r"_s\d+$", "", name)


class CappedShareSampler(torch.utils.data.Sampler):
    """Every record of the uncapped sources each epoch, plus a fresh random subset of the capped
    family sized so that family fills at most `cap` of the epoch."""

    def __init__(self, capped_mask, cap, seed):
        capped_mask = np.asarray(capped_mask, dtype=bool)
        self.capped, self.other = np.flatnonzero(capped_mask), np.flatnonzero(~capped_mask)
        if 0 < cap < 1 and len(self.other) and len(self.capped):
            self.n_capped = min(len(self.capped), int(cap / (1.0 - cap) * len(self.other)))
        else:
            self.n_capped = len(self.capped)
        self.seed, self.epoch = seed, 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.other) + self.n_capped

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoch])
        pick = (
            rng.choice(self.capped, size=self.n_capped, replace=False)
            if self.n_capped
            else self.capped[:0]
        )
        yield from rng.permutation(np.concatenate([self.other, pick])).tolist()


def cache_path(cache_dir, source):
    return Path(cache_dir) / f"{source}.npz"
