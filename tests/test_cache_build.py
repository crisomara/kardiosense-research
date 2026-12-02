"""Cache builders on tiny generated sources in each real file format.

These check what each builder writes (arrays and sidecar), read straight from the `.npz`, before
any load-time rule. `test_build_caches_then_load` checks the round trip through `load_cache`.
"""

from __future__ import annotations

import csv
import json
import zipfile

import numpy as np
import pytest

from kardiosense_research.constants import CLASS_LABELS, LEAD_NAMES
from kardiosense_research.data import build_hdf5, build_wfdb, cache_writer
from kardiosense_research.data.dataset import load_cache

C = {c: i for i, c in enumerate(CLASS_LABELS)}
LEADS12 = list(LEAD_NAMES)


def _ecg(n_samples, fs, n_leads=12, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples) / fs
    base = 0.8 * np.sin(2 * np.pi * 1.2 * t) + 0.1 * rng.standard_normal(n_samples)
    return np.stack([base * (1 + 0.1 * k) for k in range(n_leads)], axis=1).astype(np.float32)


def _raw(path):
    with np.load(path) as data:
        arrays = {k: data[k] for k in data.files}
    arrays["meta"] = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    return arrays


def _write_wfdb(dir_, name, signal, fs, leads, comments):
    import wfdb

    dir_.mkdir(parents=True, exist_ok=True)
    wfdb.wrsamp(
        name,
        fs=fs,
        units=["mV"] * signal.shape[1],
        sig_name=leads,
        p_signal=signal.astype(np.float64),
        fmt=["16"] * signal.shape[1],
        comments=comments,
        write_dir=str(dir_),
    )


def test_wfdb_cache_snomed_all_known(tmp_path):
    src = tmp_path / "src"
    _write_wfdb(src / "g1", "R001", _ecg(5000, 500), 500, LEADS12, ["Dx: 426177001"])
    _write_wfdb(
        src / "g1", "R002", _ecg(5000, 500, 12, 1), 500, LEADS12, ["Dx: 164889003,713427006"]
    )
    c = _raw(build_wfdb.build_wfdb_cache(src, tmp_path / "c.npz", source="test"))
    assert c["X"].shape == (2, 5000, 12) and c["X"].dtype == np.float16
    assert list(c["ids"]) == ["R001", "R002"]
    assert c["Y"][0, C["NORM"]] == 1 and c["Y"][0].sum() == 1
    assert c["Y"][1, C["AFIB"]] == 1 and c["Y"][1, C["CD"]] == 1 and c["Y"][1, C["NORM"]] == 0
    assert c["Y_known"].all()
    assert c["meta"]["label_crosswalk_version"] == "v3.1" and c["meta"]["source"] == "test"


def test_wfdb_lead_names_are_normalised_and_missing_leads_masked(tmp_path):
    src = tmp_path / "src"
    _write_wfdb(src, "R001", _ecg(2570, 257, 3), 257, ["I", "AVR", "V1"], ["Dx: 426783006"])
    c = _raw(build_wfdb.build_wfdb_cache(src, tmp_path / "c.npz", source="incart"))
    present = [LEADS12[i] for i in np.flatnonzero(c["mask"][0])]
    assert present == ["I", "aVR", "V1"]


def test_ptbxl_cache_afib_at_any_likelihood_groups_and_drop(tmp_path):
    d = tmp_path / "ptbxl"
    for k in (1, 2, 3):
        _write_wfdb(
            d / "records500" / "00000", f"0000{k}_hr", _ecg(5000, 500, 12, k), 500, LEADS12, []
        )
    with open(d / "scp_statements.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["", "diagnostic", "diagnostic_class"])
        w.writerows([["NORM", "1.0", "NORM"], ["IMI", "1.0", "MI"], ["AFIB", "0.0", ""]])
    with open(d / "ptbxl_database.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ecg_id", "patient_id", "scp_codes", "filename_hr"])
        w.writerow(["1", "15709.0", "{'AFIB': 0.0, 'IMI': 100.0}", "records500/00000/00001_hr"])
        w.writerow(["2", "15709.0", "{'NORM': 100.0}", "records500/00000/00002_hr"])
        w.writerow(["3", "13243.0", "{'IMI': 50.0}", "records500/00000/00003_hr"])
    c = _raw(build_wfdb.build_ptbxl_cache(d, tmp_path / "p.npz"))
    assert list(c["ids"]) == ["1", "2"] and list(c["groups"]) == ["15709", "15709"]
    assert c["Y"][0, C["AFIB"]] == 1 and c["Y"][0, C["MI"]] == 1
    assert c["meta"]["skipped"] == {"no_positive_label": 1} and c["meta"]["n_patients"] == 1


def test_cinc2017_single_lead_afib_only(tmp_path):
    from scipy.io import savemat

    d = tmp_path / "cinc"
    (d / "training2017").mkdir(parents=True)
    for rid, seconds in (("A00001", 30), ("A00002", 9)):
        val = (_ecg(300 * seconds, 300, 1)[:, 0] * 1000).astype(np.int16)[None]
        savemat(d / "training2017" / f"{rid}.mat", {"val": val})
    with open(d / "REFERENCE-v3.csv", "w", newline="") as f:
        csv.writer(f).writerows([["A00001", "A"], ["A00002", "N"]])
    c = _raw(build_wfdb.build_cinc2017_cache(d, tmp_path / "cinc.npz"))
    assert c["mask"].sum(axis=1).tolist() == [1.0, 1.0] and c["mask"][:, 0].all()
    assert c["Y"][0, C["AFIB"]] == 1 and c["Y"][1, C["AFIB"]] == 0
    assert c["Y_known"].sum() == 2


def _write_code15(d, n_patients, per_patient, zipped=False, flat_lead=None, blank=None):
    import h5py

    d.mkdir(parents=True, exist_ok=True)
    n = n_patients * per_patient
    tracings = np.stack([_ecg(4096, 400, 12, s) for s in range(n)])
    if flat_lead is not None:
        tracings[0, :, flat_lead] = 0.0
    if blank is not None:
        tracings[blank] = 0.0
    with h5py.File(d / "exams_part0.hdf5", "w") as f:
        f.create_dataset("tracings", data=tracings[::-1])  # HDF5 order differs from the CSV
        f.create_dataset("exam_id", data=np.arange(n)[::-1])
    with open(d / "exams.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "exam_id",
                "1dAVb",
                "RBBB",
                "LBBB",
                "SB",
                "ST",
                "AF",
                "patient_id",
                "normal_ecg",
                "trace_file",
            ]
        )
        for i in range(n):
            af = "True" if i == 1 else "False"
            normal = "False" if i in (1, 2) else "True"
            w.writerow(
                [
                    str(i),
                    "False",
                    "False",
                    "False",
                    "False",
                    "False",
                    af,
                    f"p{i // per_patient}",
                    normal,
                    "exams_part0.hdf5",
                ]
            )
    if zipped:
        with zipfile.ZipFile(d / "exams_part0.zip", "w", zipfile.ZIP_DEFLATED) as z:
            z.write(d / "exams_part0.hdf5", "exams_part0.hdf5")
        (d / "exams_part0.hdf5").unlink()
    return tracings


def test_code15_joins_on_exam_id_and_drops_code_test_duplicates(tmp_path):
    import h5py

    tracings = _write_code15(tmp_path / "code15", 2, 2)
    with h5py.File(tmp_path / "code_test.hdf5", "w") as f:  # exam 3 again, in 1e-4 V units
        f.create_dataset("tracings", data=(tracings[3] * 10.0)[None])
    out = build_hdf5.build_code15_cache(
        tmp_path / "code15",
        tmp_path / "c.npz",
        code_test_hdf5=tmp_path / "code_test.hdf5",
        parts=(0,),
        source_name="code15_s1",
    )
    c = _raw(out)
    by_id = {int(i): k for k, i in enumerate(c["ids"])}
    assert sorted(by_id) == [0, 1, 2]
    assert c["meta"]["skipped"] == {"code_test_duplicate": 1}
    assert c["Y"][by_id[1], C["AFIB"]] == 1 and c["Y"][by_id[0], C["NORM"]] == 1
    assert c["meta"]["group_namespace"] == "code15" and c["meta"]["source"] == "code15_s1"
    assert {CLASS_LABELS[i] for i in np.flatnonzero(c["Y_known"][0])} == {"NORM", "AFIB", "CD"}


def test_code15_zipped_part_flat_lead_and_blank_exam(tmp_path, monkeypatch):
    scratch = tmp_path / "scratch"
    monkeypatch.setenv(cache_writer.SPILL_DIR_ENV, str(scratch))
    _write_code15(tmp_path / "code15", 2, 2, zipped=True, flat_lead=3, blank=2)
    c = _raw(build_hdf5.build_code15_cache(tmp_path / "code15", tmp_path / "z.npz"))
    by_id = {int(i): k for k, i in enumerate(c["ids"])}
    assert sorted(by_id) == [0, 1, 3]
    assert c["mask"][by_id[0], 3] == 0 and c["mask"][by_id[0]].sum() == 11
    assert c["meta"]["skipped"] == {"blank_recording": 1}
    assert not list(scratch.glob("code15_*")), "the extracted part was not removed"


def test_code15_missing_part_is_reported_not_fatal(tmp_path):
    _write_code15(tmp_path / "code15", 2, 2)
    with open(tmp_path / "code15" / "exams.csv", "a", newline="") as f:
        row = ["99", "False", "False", "False", "False", "False", "False", "p9", "True"]
        csv.writer(f).writerow([*row, "exams_part5.hdf5"])
    c = _raw(build_hdf5.build_code15_cache(tmp_path / "code15", tmp_path / "c.npz"))
    assert len(c["ids"]) == 4 and c["meta"]["skipped"] == {"missing_part": 1}


def test_code15_shard_plan_is_six_shards_of_three_parts():
    plan = build_hdf5.code15_shard_plan()
    assert [name for name, _ in plan] == [f"code15_s{i}" for i in range(1, 7)]
    assert plan[0][1] == (0, 1, 2) and plan[-1][1] == (15, 16, 17)


def test_code15_shards_build_only_their_parts_and_resume(tmp_path):
    import h5py

    d = tmp_path / "code15"
    _write_code15(d, 2, 2)
    with h5py.File(d / "exams_part3.hdf5", "w") as f:  # one exam in the second shard
        f.create_dataset("tracings", data=_ecg(4096, 400, 12, 9)[None])
        f.create_dataset("exam_id", data=np.array([50]))
    with open(d / "exams.csv", "a", newline="") as f:
        row = ["50", "False", "False", "False", "False", "False", "False", "p0", "True"]
        csv.writer(f).writerow([*row, "exams_part3.hdf5"])
    with h5py.File(tmp_path / "ct.hdf5", "w") as f:
        f.create_dataset("tracings", data=_ecg(4096, 400, 12, 77)[None])
    out = tmp_path / "caches"
    built = build_hdf5.build_code15_shards(
        d, out, tmp_path / "ct.hdf5", shards=["code15_s1", "code15_s2"]
    )
    assert [p.name for p in built] == ["code15_s1.npz", "code15_s2.npz"]
    s1, s2 = _raw(built[0]), _raw(built[1])
    assert len(s1["ids"]) == 4 and list(s2["ids"]) == ["50"]
    assert s1["meta"]["parts"] == [0, 1, 2] and s2["meta"]["parts"] == [3, 4, 5]
    assert s2["meta"]["code_test_dedup"] is True and list(s2["groups"]) == ["p0"]
    stamp = built[0].stat().st_mtime_ns
    build_hdf5.build_code15_shards(d, out, tmp_path / "ct.hdf5", shards=["code15_s1"])
    assert built[0].stat().st_mtime_ns == stamp  # an existing shard is not rebuilt


def test_samitrop_code_test_and_sph(tmp_path):
    import h5py

    st = tmp_path / "samitrop"
    st.mkdir()
    with h5py.File(st / "exams.hdf5", "w") as f:
        f.create_dataset("tracings", data=np.stack([_ecg(4096, 400, 12, s) * 10 for s in range(2)]))
        f.create_dataset("exam_id", data=np.array([77, 88]))
    c = _raw(build_hdf5.build_samitrop_cache(st, tmp_path / "st.npz"))
    assert list(c["ids"]) == ["77", "88"] and c["Y_known"].sum() == 2
    assert c["Y"][:, C["CARDIOMYOPATHY"]].all()

    ct = tmp_path / "code_test"
    (ct / "annotations").mkdir(parents=True)
    with h5py.File(ct / "ecg_tracings.hdf5", "w") as f:
        f.create_dataset("tracings", data=np.stack([_ecg(4096, 400, 12, s) * 10 for s in range(2)]))
    with open(ct / "annotations" / "gold_standard.csv", "w", newline="") as f:
        csv.writer(f).writerows(
            [
                ["1dAVb", "RBBB", "LBBB", "SB", "AF", "ST"],
                ["0", "0", "0", "0", "1", "0"],
                ["0", "0", "0", "1", "0", "1"],
            ]
        )
    c = _raw(build_hdf5.build_code_test_cache(ct, tmp_path / "ct.npz"))
    assert c["Y"][0, C["AFIB"]] == 1 and c["Y"][1].sum() == 0
    assert {CLASS_LABELS[i] for i in np.flatnonzero(c["Y_known"][0])} == {"AFIB", "CD"}

    sph = tmp_path / "sph"
    (sph / "records").mkdir(parents=True)
    rows = [("A2", "161+332;147", "S1"), ("A1", "155", "S1"), ("A3", "60+308", "S2")]
    with open(sph / "metadata.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ECG_ID", "AHA_Code", "Patient_ID"])
        for k, (ecg_id, code, pid) in enumerate(rows):
            w.writerow([ecg_id, code, pid])
            with h5py.File(sph / "records" / f"{ecg_id}.h5", "w") as h:
                h.create_dataset("ecg", data=_ecg(6000, 500, 12, k).T.astype(np.float16))
    c = _raw(build_hdf5.build_sph_cache(sph, tmp_path / "sph.npz"))
    assert list(c["ids"]) == ["A2", "A1", "A3"] and list(c["groups"]) == ["S1", "S1", "S2"]
    assert c["Y"][0, C["MI"]] == 1 and c["Y"][1, C["NORM"]] == 1 and c["Y"][2].sum() == 0


def test_sph_flat_lead_blank_missing_and_drop_unlabelled(tmp_path):
    import h5py

    sph = tmp_path / "sph"
    (sph / "records").mkdir(parents=True)
    rows = [("B1", "22", "P1"), ("B2", "60", "P2"), ("B3", "50", "P3"), ("B4", "1", "P4")]
    with open(sph / "metadata.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ECG_ID", "AHA_Code", "Patient_ID"])
        w.writerows(rows)
    signals = {
        "B1": _ecg(5000, 500, 12, 1),
        "B2": _ecg(5000, 500, 12, 2),
        "B3": np.zeros((5000, 12)),
    }
    signals["B1"][:, 4] = 0.0  # one all-zero lead
    for ecg_id, signal in signals.items():  # B4 has no file
        with h5py.File(sph / "records" / f"{ecg_id}.h5", "w") as h:
            h.create_dataset("ecg", data=signal.T.astype(np.float16))
    c = _raw(build_hdf5.build_sph_cache(sph, tmp_path / "keep.npz"))
    assert list(c["ids"]) == ["B1", "B2"] and c["mask"][0, 4] == 0 and c["mask"][1].all()
    assert c["meta"]["skipped"] == {"blank_recording": 1, "missing_record": 1}
    # The count is taken before the blank check, so the wholly blank record B3 is in it too.
    assert c["meta"]["records_with_a_flat_lead_marked_absent"] == 2
    c = _raw(build_hdf5.build_sph_cache(sph, tmp_path / "drop.npz", keep_unlabelled=False))
    assert list(c["ids"]) == ["B1"]
    assert c["meta"]["skipped"] == {
        "no_positive_label": 1,
        "blank_recording": 1,
        "missing_record": 1,
    }


def test_spill_to_disk_gives_the_same_cache(tmp_path, monkeypatch):
    src = tmp_path / "src"
    _write_wfdb(src, "R001", _ecg(5000, 500), 500, LEADS12, ["Dx: 426177001"])
    _write_wfdb(src, "R002", _ecg(5000, 500, 12, 1), 500, LEADS12, ["Dx: 164889003"])
    in_ram = _raw(build_wfdb.build_wfdb_cache(src, tmp_path / "ram.npz", source="t"))
    monkeypatch.setattr(cache_writer, "SPILL_THRESHOLD_BYTES", 0)
    monkeypatch.setenv(cache_writer.SPILL_DIR_ENV, str(tmp_path / "scratch"))
    spilled = _raw(build_wfdb.build_wfdb_cache(src, tmp_path / "spill.npz", source="t"))
    np.testing.assert_array_equal(spilled["X"], in_ram["X"])
    assert list((tmp_path / "scratch").iterdir()) == []


def test_build_caches_then_load(tmp_path):
    from kardiosense_research.data.build_caches import build_caches

    raw = tmp_path / "raw"
    folder = raw / "challenge2021" / "training" / "georgia" / "g1"
    _write_wfdb(folder, "E001", _ecg(5000, 500), 500, LEADS12, ["Dx: 164889003"])
    _write_wfdb(folder, "E002", _ecg(5000, 500, 12, 2), 500, LEADS12, ["Dx: 426783006"])
    built = build_caches(raw, tmp_path / "caches", ["georgia"])
    cache = load_cache(built[0])
    assert cache["meta"]["source"] == "georgia" and cache["X"].shape == (2, 5000, 12)
    assert isinstance(cache["X"], np.memmap)  # the builder's file can be mapped, not read whole
    assert cache["Y_known"][:, C["CARDIOMYOPATHY"]].sum() == 0  # masked at load (run-4 rule)
    assert build_caches(raw, tmp_path / "caches", ["georgia"]) == built  # second call skips
    with pytest.raises(FileNotFoundError, match="kardiosense fetch"):
        build_caches(raw, tmp_path / "caches", ["sph"])


def test_cli_build_cache_from_the_fetch_layout_to_the_training_loader(
    tmp_path, capsys, monkeypatch
):
    import h5py

    from kardiosense_research import cli

    # --scratch-dir sets this variable for the process; monkeypatch restores it afterwards.
    monkeypatch.setenv(cache_writer.SPILL_DIR_ENV, str(tmp_path / "scratch"))
    raw, caches = tmp_path / "raw", tmp_path / "caches"
    tracings = _write_code15(raw / "code15", 2, 2, zipped=True)
    ct = raw / "code_test" / "data"  # the folder CODE-test's data.zip unpacks to
    (ct / "annotations").mkdir(parents=True)
    with h5py.File(ct / "ecg_tracings.hdf5", "w") as f:  # exam 3 again, in 1e-4 V units
        f.create_dataset("tracings", data=(tracings[3] * 10.0)[None])
    with open(ct / "annotations" / "gold_standard.csv", "w", newline="") as f:
        csv.writer(f).writerows(
            [["1dAVb", "RBBB", "LBBB", "SB", "AF", "ST"], ["0", "1", "0", "0", "0", "0"]]
        )
    argv = ["build-cache", "--raw-dir", str(raw), "--cache-dir", str(caches)]
    argv += ["--scratch-dir", str(tmp_path / "scratch"), "--caches", "code15_s1,code_test"]
    assert cli.main(argv) == 0
    out = capsys.readouterr().out
    assert out.index("[build] code_test") < out.index("[shard] code15_s1")  # dedup reference first
    shard = load_cache(caches / "code15_s1.npz")
    assert shard["meta"]["code_test_dedup"] is True
    assert shard["meta"]["skipped"] == {"code_test_duplicate": 1}
    by_id = {int(i): k for k, i in enumerate(shard["ids"])}
    assert sorted(by_id) == [0, 1, 2] and shard["groups"] is not None
    # Run-4 load rule: exam 2 is neither normal nor AFIB nor CD, so its NORM label is unknown.
    assert shard["Y_known"][by_id[2], C["NORM"]] == 0 and shard["Y_known"][by_id[0], C["NORM"]] == 1
    held_out = load_cache(caches / "code_test.npz")
    assert held_out["Y"][0, C["CD"]] == 1 and held_out["Y_known"][0, C["NORM"]] == 0
    assert cli.main(argv) == 0  # a rerun finds both caches and builds nothing
    assert "[build]" not in capsys.readouterr().out
