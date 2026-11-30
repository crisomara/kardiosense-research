import json

import numpy as np
import pytest

from kardiosense_research.constants import CLASS_LABELS, LEAD_NAMES, N_SAMPLES
from kardiosense_research.data import synthetic
from kardiosense_research.data.dataset import (
    CappedShareSampler,
    EdgeBlank,
    LeadDropout,
    PooledCacheDataset,
    code15_unexplained,
    lead_mask_for,
    load_cache,
    source_family,
    split_indices,
)
from kardiosense_research.data.preprocess import (
    neutralise_flat_edges,
    normalize_lead_names,
    preprocess_ecg,
    select_leads_by_name,
    v31_model_input,
)

NORM, AFIB, CD, CMP = (CLASS_LABELS.index(c) for c in ("NORM", "AFIB", "CD", "CARDIOMYOPATHY"))


def test_load_cache_applies_the_run4_label_rules(tiny_caches):
    code15 = load_cache(tiny_caches / "code15_s1.npz")
    unexplained = code15_unexplained(code15["Y"])
    assert unexplained.any()
    assert (code15["Y_known"][unexplained, NORM] == 0).all()
    assert (code15["Y_known"][~unexplained, NORM] == 1).all()
    for source in ("ptbxl", "samitrop", "georgia"):
        assert (load_cache(tiny_caches / f"{source}.npz")["Y_known"][:, CMP] == 0).all()
    ptbxl = load_cache(tiny_caches / "ptbxl.npz")
    assert (ptbxl["Y_known"][:, NORM] == 1).all()  # the NORM rule touches CODE-15 % only


def test_load_cache_refuses_another_crosswalk(tmp_path, tiny_caches):
    for suffix in (".npz", ".json"):
        (tmp_path / f"old{suffix}").write_bytes((tiny_caches / f"cinc2017{suffix}").read_bytes())
    meta = json.loads((tmp_path / "old.json").read_text())
    meta["label_crosswalk_version"] = "v3.0"
    (tmp_path / "old.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="crosswalk"):
        load_cache(tmp_path / "old.npz")


def test_split_is_by_patient_and_pools_code15_shards(tiny_caches):
    paths = [str(tiny_caches / f"{s}.npz") for s in ("ptbxl", "code15_s1", "code15_s2", "cinc2017")]
    train, val = split_indices(paths, val_fraction=0.25, seed=42)
    assert len(train) + len(val) == 24 + 20 + 20 + 10
    assert set(train).isdisjoint(val)
    caches = [load_cache(p) for p in paths]

    def groups(rows):
        return {str(caches[s]["groups"][r]) for s, r in rows if caches[s]["groups"] is not None}

    assert groups(train) and groups(train).isdisjoint(groups(val))
    assert split_indices(paths, val_fraction=0.25, seed=42) == (train, val)


def test_capped_share_sampler_length_and_epochs():
    capped = np.array([True] * 80 + [False] * 30)
    sampler = CappedShareSampler(capped, cap=0.4, seed=42)
    assert len(sampler) == 30 + int(0.4 / 0.6 * 30)
    first = list(sampler)
    sampler.set_epoch(1)
    second = list(sampler)
    assert len(set(first)) == len(first) == len(second)
    assert set(np.flatnonzero(~capped)) <= set(first) and set(np.flatnonzero(~capped)) <= set(
        second
    )
    assert set(first) != set(second)  # a fresh capped subset every epoch
    assert source_family("code15_s3") == "code15" and source_family("ptbxl") == "ptbxl"


def test_lead_dropout_only_removes_leads():
    configurations = {"12": LEAD_NAMES, "R3": ("I", "II", "V2")}
    dropout = LeadDropout(configurations, {"12": 0.5, "R3": 0.5}, seed=0, random_share=0.15)
    sig, mask = np.ones((N_SAMPLES, 12), np.float32), np.ones(12, np.float32)
    mask[7], sig[:, 7] = 0.0, 0.0  # a lead the source never recorded
    for _ in range(50):
        out_sig, out_mask = dropout(sig, mask.copy())
        assert out_mask[7] == 0.0 and out_mask.sum() >= 1
        assert ((out_sig[0] > 0) == (out_mask > 0)).all()
    assert lead_mask_for(("I", "V2")).tolist() == [1.0, 0, 0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0]


def test_edge_blank_and_flat_edges():
    blank = EdgeBlank(p=1.0, max_s=0.1, fs=500, seed=0)
    out = blank(np.ones((N_SAMPLES, 12), np.float32))
    rng = np.random.default_rng(0 + 7919)
    rng.random()
    head, tail = (int(v) for v in rng.integers(0, 51, size=2))
    assert (out[:head] == 0).all() and (out[N_SAMPLES - tail :] == 0).all()
    assert out.sum() == 12 * (N_SAMPLES - head - tail)
    t = np.arange(N_SAMPLES) / 500
    sig = np.tile(np.sin(2 * np.pi * t)[:, None], (1, 12)).astype(np.float32)
    sig[:100] = 0.7  # padding: a constant run at the start
    fixed = neutralise_flat_edges(sig, np.ones(12))
    assert (fixed[:100] == 0).all() and np.allclose(fixed[200:], sig[200:])


def test_dataset_items_mask_flat_leads(tiny_caches):
    ds = PooledCacheDataset([tiny_caches / "cinc2017.npz"])
    sig, mask, y, known, source = ds[0]
    assert sig.shape == (12, N_SAMPLES) and mask.tolist() == [1.0] + [0.0] * 11
    assert known.tolist() == [0, 0, 1, 0, 0, 0, 0] and source == 0


def test_preprocess_and_model_input():
    rng = np.random.default_rng(0)
    raw = synthetic.synthetic_ecg({"NORM": 1}, rng, fs=250, seconds=12)
    clean = preprocess_ecg(raw, source_fs=250)
    assert clean.shape == (N_SAMPLES, 12)
    assert np.allclose(clean.mean(axis=0), 0, atol=1e-4) and np.allclose(
        clean.std(axis=0), 1, atol=1e-3
    )
    assert normalize_lead_names(["AVR", "avl", "V1", "X"]) == ["aVR", "aVL", "V1", "X"]
    signal, mask = select_leads_by_name(clean[:, :3], ["II", "I", "V2"], LEAD_NAMES)
    assert mask.tolist() == [1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0]
    signal[:, 7] = 0.0
    out, out_mask = v31_model_input(signal, mask)
    assert out_mask.tolist() == [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] and (out[:, 7] == 0).all()
