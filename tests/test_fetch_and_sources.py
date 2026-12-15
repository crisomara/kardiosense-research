"""Source table, raw layout lookup and the fetch step, with the network replaced by fakes."""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
import urllib.error
import zipfile

import pytest

from kardiosense_research import cli, pipeline
from kardiosense_research import config as cfg
from kardiosense_research.data import fetch, sources
from kardiosense_research.pipeline import steps


class _Response:
    """Stands in for an HTTP response: status, headers, read(n) and a context manager.

    `cut` delivers only that many bytes while announcing the full length, like a dropped link.
    """

    def __init__(self, data: bytes, status: int, cut: int | None = None):
        self.status, self.headers = status, {"Content-Length": str(len(data))}
        self._buffer = io.BytesIO(data[:cut] if cut is not None else data)

    def read(self, n: int = -1) -> bytes:
        return self._buffer.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _fake_server(payload: bytes, honour_range: bool, seen: list, cut_first: int | None = None):
    def get(url, headers=None, timeout=120):
        rng = (headers or {}).get("Range")
        seen.append(rng)
        cut = cut_first if len(seen) == 1 else None
        if rng and honour_range:
            return _Response(payload[int(rng.split("=")[1].rstrip("-")) :], 206, cut)
        return _Response(payload, 200, cut)

    return get


def test_every_run4_cache_has_a_source_and_every_source_is_open():
    run = cfg.load_run_config()
    for name in run["train_sources"] + run["heldout_sources"]:
        assert name in sources.CACHES
    needed = sources.raw_sources_for(run["train_sources"] + run["heldout_sources"])
    assert sorted(needed) == sorted(sources.RAW_SOURCES)
    for entry in sources.RAW_SOURCES.values():
        assert entry["licence"] in {"CC BY 4.0", "ODC-BY 1.0", "CC0 1.0"}
        for _, url in entry.get("files", []):
            assert url.startswith("https://")


def test_code15_needs_code_test():
    assert sources.raw_sources_for(["code15_s1"]) == ["code15", "code_test"]


def test_builder_input_finds_the_marker_folder(tmp_path):
    inner = tmp_path / "raw" / "ptbxl" / "ptb-xl-a-large-dataset-1.0.3"
    inner.mkdir(parents=True)
    (inner / "ptbxl_database.csv").write_text("ecg_id\n", encoding="utf-8")
    assert sources.builder_input(tmp_path / "raw", "ptbxl") == inner
    (tmp_path / "raw" / "ecg_arrhythmia" / "x" / "WFDBRecords" / "01").mkdir(parents=True)
    found = sources.builder_input(tmp_path / "raw", "ecg_arrhythmia")
    assert found.name == "WFDBRecords"


def test_extract_zip_and_plain_tar_then_skip(tmp_path):
    archive = tmp_path / "data.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("data/ecg_tracings.hdf5", b"x")
    fetch.extract(archive)
    assert (tmp_path / "data" / "ecg_tracings.hdf5").exists() and not archive.exists()
    assert (tmp_path / "data.zip.extracted").exists()
    fetch.extract(archive)  # marker present: nothing to do

    tar_path = tmp_path / "records.tar.gz"  # SPH ships an uncompressed tar under this name
    with tarfile.open(tar_path, "w") as t:
        info = tarfile.TarInfo("records/A00001.h5")
        info.size = 1
        t.addfile(info, io.BytesIO(b"y"))
    fetch.extract(tar_path)
    assert (tmp_path / "records" / "A00001.h5").exists()


def test_extract_deletes_an_archive_it_cannot_read(tmp_path):
    archive = tmp_path / "ptb-xl-1.0.3.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("ptbxl_database.csv", b"ecg_id\n" * 2000)
    archive.write_bytes(archive.read_bytes()[:500])  # a download cut short
    with pytest.raises(RuntimeError, match="run fetch again"):
        fetch.extract(archive)
    assert not archive.exists() and not (tmp_path / "ptb-xl-1.0.3.zip.extracted").exists()


def test_pipeline_runs_every_step_in_order(tmp_path):
    plan = steps(tmp_path / "data", tmp_path / "out", "cuda", 8, False, False)
    assert [s[0] for s in plan] == [
        "fetch",
        "build-cache",
        "check",
        "train",
        "evaluate",
        "choose-leads",
        "nhanes-fetch",
        "structured-fit",
    ]
    raw, caches = str(tmp_path / "data" / "raw"), str(tmp_path / "data" / "caches")
    assert plan[0] == ["fetch", "--raw-dir", raw, "--cache-dir", caches]
    assert plan[1][:5] == ["build-cache", "--raw-dir", raw, "--cache-dir", caches]
    parser = cli.build_parser()
    with_options = steps(
        tmp_path / "d", tmp_path / "o", "cpu", 2, False, False, "42", "run.json", "leads.json"
    )
    for argv in plan + with_options:  # every step is a command line the parser accepts
        assert parser.parse_args(argv).command == argv[0]
    only_structured = steps(tmp_path / "d", tmp_path / "o", "cpu", None, True, False)
    assert [s[0] for s in only_structured] == ["nhanes-fetch", "structured-fit"]


def test_pipeline_stops_on_a_failed_step_but_not_on_a_finding(tmp_path, monkeypatch):
    calls = []

    def fake_main(argv):
        calls.append(argv[0])
        return 1 if argv[0] in ("check", "train") else 0

    monkeypatch.setattr(cli, "main", fake_main)
    assert pipeline.run(tmp_path / "d", tmp_path / "o", skip_structured=True) == 1
    assert calls == ["fetch", "build-cache", "check", "train"]  # check differs: noted, not fatal
    calls.clear()
    assert pipeline.run(tmp_path / "d", tmp_path / "o", skip_structured=True, strict=True) == 1
    assert calls == ["fetch", "build-cache", "check"]


@pytest.mark.parametrize("honour_range", [True, False])
def test_download_resumes_a_partial_file(tmp_path, monkeypatch, honour_range):
    payload = bytes(range(256)) * 40
    seen: list = []
    monkeypatch.setattr(fetch, "_get", _fake_server(payload, honour_range, seen))
    target = tmp_path / "f.zip"
    (tmp_path / "f.zip.part").write_bytes(payload[:1000])
    fetch.download("https://example.org/f.zip", target, size=len(payload))
    assert target.read_bytes() == payload and not (tmp_path / "f.zip.part").exists()
    assert seen == ["bytes=1000-"]
    fetch.download("https://example.org/f.zip", target, size=len(payload))
    assert seen == ["bytes=1000-"]  # a finished file is not fetched again


def test_download_resumes_after_a_transfer_cut_short(tmp_path, monkeypatch):
    payload = bytes(range(256)) * 40
    seen: list = []
    monkeypatch.setattr(fetch, "_get", _fake_server(payload, True, seen, cut_first=3000))
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    target = tmp_path / "records.tar.gz"
    fetch.download("https://example.org/records.tar.gz", target)  # size unknown beforehand
    assert target.read_bytes() == payload
    assert seen == [None, "bytes=3000-"]


def test_download_refuses_plain_http():
    with pytest.raises(ValueError, match="non-https"):
        fetch._get("http://example.org/f.zip")


def test_download_does_not_retry_a_missing_file(tmp_path, monkeypatch):
    calls = []

    def get(url, headers=None, timeout=120):
        calls.append(url)
        raise urllib.error.HTTPError(url, 404, "Not Found", None, None)

    monkeypatch.setattr(fetch, "_get", get)
    with pytest.raises(RuntimeError, match="HTTP 404"):
        fetch.download("https://example.org/gone.zip", tmp_path / "gone.zip")
    assert len(calls) == 1


def test_download_drops_a_part_file_of_the_wrong_length(tmp_path, monkeypatch):
    payload = bytes(range(256)) * 4
    monkeypatch.setattr(fetch, "_get", _fake_server(payload, True, []))
    target = tmp_path / "exams.csv"
    with pytest.raises(RuntimeError, match="expected 9999"):
        fetch.download("https://example.org/exams.csv", target, size=9999)
    assert not target.exists() and not (tmp_path / "exams.csv.part").exists()


def test_zenodo_file_list_is_retried(monkeypatch):
    listing = {
        "files": [
            {"key": "exams.csv", "size": 3, "checksum": "md5:abc", "links": {"self": "https://z/e"}}
        ]
    }
    attempts = []

    def get(url, headers=None, timeout=120):
        attempts.append(url)
        if len(attempts) < 3:
            raise urllib.error.URLError("name resolution failed")
        return _Response(json.dumps(listing).encode(), 200)

    monkeypatch.setattr(fetch, "_get", get)
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    files = fetch.zenodo_files("4916206")
    assert len(attempts) == 3 and attempts[0].endswith("/api/records/4916206")
    assert files == [
        {"name": "exams.csv", "size": 3, "algo": "md5", "digest": "abc", "url": "https://z/e"}
    ]


def test_zenodo_file_is_fetched_again_after_a_checksum_mismatch(tmp_path, monkeypatch):
    good = b"exam_id,patient_id\n1,2\n"
    digest = hashlib.new("md5", good, usedforsecurity=False).hexdigest()
    listing = [
        {"name": "exams.csv", "size": len(good), "algo": "md5", "digest": digest, "url": "u"}
    ]
    monkeypatch.setattr(fetch, "zenodo_files", lambda record: listing)
    bodies = [b"exam_id,patient_id\n1,3\n", good]
    monkeypatch.setattr(
        fetch, "download", lambda url, target, size=None: target.write_bytes(bodies.pop(0))
    )
    assert fetch.fetch_zenodo("4916206", tmp_path) == [tmp_path / "exams.csv"]
    assert (tmp_path / "exams.csv").read_bytes() == good and bodies == []
    assert (tmp_path / "exams.csv.verified").read_text(encoding="utf-8").strip() == f"md5:{digest}"


def test_physionet_folders_are_mirrored_with_wget(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(fetch.shutil, "which", lambda name: "/usr/bin/wget")
    monkeypatch.setattr(fetch.subprocess, "call", lambda command: calls.append(command) or 0)
    entry = sources.RAW_SOURCES["challenge2021"]
    fetch.fetch_physionet_folders(entry["base"], entry["folders"], tmp_path)
    assert [c[-1] for c in calls] == [entry["base"] + f for f in entry["folders"]]
    # files/challenge-2021/1.0.3 is cut, so the builders find <raw>/challenge2021/training/<folder>
    assert all({"-r", "-N", "-c", "-np", "-nH", "--cut-dirs=3"} <= set(c) for c in calls)
    assert (tmp_path / "training_georgia.mirrored").exists()
    fetch.fetch_physionet_folders(entry["base"], entry["folders"], tmp_path)
    assert len(calls) == len(entry["folders"])  # a mirrored folder is not walked again


def test_a_failed_mirror_is_tried_again(tmp_path, monkeypatch):
    codes = [0, 4]  # the second folder fails on a network error
    monkeypatch.setattr(fetch.shutil, "which", lambda name: "/usr/bin/wget")
    monkeypatch.setattr(fetch.subprocess, "call", lambda command: codes.pop(0))
    entry = sources.RAW_SOURCES["challenge2021"]
    with pytest.raises(RuntimeError, match="rerun to resume"):
        fetch.fetch_physionet_folders(entry["base"], entry["folders"], tmp_path)
    assert [p.name for p in tmp_path.glob("*.mirrored")] == ["training_cpsc_2018.mirrored"]


def test_cli_fetch_picks_the_sources_the_caches_need(tmp_path, monkeypatch):
    got = []
    monkeypatch.setattr(fetch, "fetch_all", lambda raw_dir, names: got.append(names) or [])
    assert cli.main(["fetch", "--raw-dir", str(tmp_path)]) == 0
    assert cli.main(["fetch", "--raw-dir", str(tmp_path), "--caches", "code15_s1"]) == 0
    assert cli.main(["fetch", "--raw-dir", str(tmp_path), "--sources", "sph"]) == 0
    assert sorted(got[0]) == sorted(sources.RAW_SOURCES)
    assert got[1:] == [["code15", "code_test"], ["sph"]]


def test_cli_fetch_skips_the_sources_of_built_caches(tmp_path, monkeypatch):
    got = []
    monkeypatch.setattr(fetch, "fetch_all", lambda raw_dir, names: got.append(names) or [])
    caches = tmp_path / "caches"
    caches.mkdir()
    for name in ("sph", "code_test", "georgia"):
        (caches / f"{name}.npz").write_bytes(b"")
        (caches / f"{name}.json").write_text("{}", encoding="utf-8")
    (caches / "cinc2017.npz").write_bytes(b"")  # no sidecar: the build did not finish
    argv = ["fetch", "--raw-dir", str(tmp_path), "--cache-dir", str(caches), "--caches"]
    assert cli.main([*argv, "sph,cinc2017,georgia,incart"]) == 0
    assert cli.main([*argv, "sph,code_test,code15_s2"]) == 0  # the shard still needs CODE-test
    assert cli.main([*argv, "sph,georgia"]) == 0  # nothing left to fetch: no call at all
    assert got == [["cinc2017", "challenge2021"], ["code15", "code_test"]]


def test_a_fetched_source_is_not_contacted_again(tmp_path, monkeypatch):
    calls = []

    def download(url, target, size=None):
        calls.append(url)
        if target.suffix == ".zip":
            with zipfile.ZipFile(target, "w") as z:
                z.writestr("training2017/A00001.mat", b"x")
        else:
            target.write_bytes(b"A00001,N\n")

    monkeypatch.setattr(fetch, "download", download)
    dest = fetch.fetch_source("cinc2017", tmp_path)
    assert len(calls) == 2 and (dest / ".fetched").exists()
    assert (dest / "training2017" / "A00001.mat").exists() and (dest / "REFERENCE-v3.csv").exists()
    assert not (dest / "training2017.zip").exists()  # unpacked, then deleted
    assert sources.builder_input(tmp_path, "cinc2017") == dest
    fetch.fetch_source("cinc2017", tmp_path)
    assert len(calls) == 2


def test_fetch_all_refuses_an_unknown_source(tmp_path):
    with pytest.raises(SystemExit, match="not_a_source"):
        fetch.fetch_all(tmp_path, ["not_a_source"])
    with pytest.raises(SystemExit, match="not_a_cache"):
        cli.main(["fetch", "--raw-dir", str(tmp_path), "--caches", "not_a_cache"])


def test_cli_reports_an_unfinished_fetch_and_a_missing_raw_folder(tmp_path, monkeypatch, capsys):
    def stopped(raw_dir, names):
        raise RuntimeError("could not download https://example.org/f.zip after 8 attempts")

    monkeypatch.setattr(fetch, "fetch_all", stopped)
    assert cli.main(["fetch", "--raw-dir", str(tmp_path), "--sources", "sph"]) == 1
    assert "Run the same command again" in capsys.readouterr().out
    argv = ["build-cache", "--raw-dir", str(tmp_path), "--cache-dir", str(tmp_path / "c")]
    assert cli.main([*argv, "--caches", "sph"]) == 1
    assert "kardiosense fetch --sources sph" in capsys.readouterr().out
