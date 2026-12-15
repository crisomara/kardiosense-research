"""The public ECG datasets run 4 used: where to download them and which cache each one feeds.

Every dataset here is openly downloadable with no account, no sign-up and no data-use agreement.
Each keeps its own licence; see NOTICE.md for the attribution each one requires.

`RAW_SOURCES` lists the downloads by raw folder name (`<raw dir>/<name>/`). `CACHES` lists the
caches the run-4 recipe reads, with the raw folder each one is built from. `download_gb` is the
size the publishers' servers reported on 30 Nov 2026 (None where the server lists no total).
"""

from __future__ import annotations

from pathlib import Path

PHYSIONET_CHALLENGE_2021 = "https://physionet.org/files/challenge-2021/1.0.3/"

RAW_SOURCES: dict[str, dict] = {
    "ptbxl": {
        "title": "PTB-XL 1.0.3",
        "licence": "CC BY 4.0",
        "doi": "10.13026/kfzx-aw45",
        "kind": "files",
        "files": [("ptb-xl-1.0.3.zip", "https://physionet.org/content/ptb-xl/get-zip/1.0.3/")],
        "download_gb": 1.84,
    },
    "code15": {
        "title": "CODE-15% 1.0.0",
        "licence": "CC BY 4.0",
        "doi": "10.5281/zenodo.4916206",
        "kind": "zenodo",
        "record": "4916206",
        "extract": False,  # the shard builder reads each zipped part in turn
        "download_gb": 46.3,
    },
    "challenge2021": {
        "title": "PhysioNet/CinC Challenge 2021 1.0.3 (four training folders)",
        "licence": "CC BY 4.0",
        "doi": "10.13026/34va-7q14",
        "kind": "physionet_folders",
        "base": PHYSIONET_CHALLENGE_2021,
        "folders": [
            "training/cpsc_2018/",
            "training/cpsc_2018_extra/",
            "training/georgia/",
            "training/st_petersburg_incart/",
        ],
        "download_gb": None,  # mirrored file by file; no total is listed
    },
    "ecg_arrhythmia": {
        "title": "A large scale 12-lead ECG database for arrhythmia study 1.0.0",
        "licence": "CC BY 4.0",
        "doi": "10.13026/wgex-er52",
        "kind": "files",
        "files": [
            (
                "ecg-arrhythmia-1.0.0.zip",
                "https://physionet.org/content/ecg-arrhythmia/get-zip/1.0.0/",
            )
        ],
        "download_gb": 2.5,
    },
    "samitrop": {
        "title": "SaMi-Trop 1.0.0",
        "licence": "CC BY 4.0",
        "doi": "10.5281/zenodo.4905618",
        "kind": "zenodo",
        "record": "4905618",
        "extract": True,
        "download_gb": 0.26,
    },
    "cinc2017": {
        "title": "PhysioNet/CinC Challenge 2017 1.0.0",
        "licence": "ODC-BY 1.0",
        "doi": "10.13026/d3hm-sf11",
        "kind": "files",
        "files": [
            (
                "training2017.zip",
                "https://physionet.org/files/challenge-2017/1.0.0/training2017.zip",
            ),
            (
                "REFERENCE-v3.csv",
                "https://physionet.org/files/challenge-2017/1.0.0/REFERENCE-v3.csv",
            ),
        ],
        "download_gb": 0.1,
    },
    "code_test": {
        "title": "CODE-test 1.0.3",
        "licence": "CC BY 4.0",
        "doi": "10.5281/zenodo.3765780",
        "kind": "zenodo",
        "record": "3765780",
        "extract": True,
        "download_gb": 0.22,
    },
    "sph": {
        "title": "SPH 12-lead ECG database (Liu et al., Sci Data 2022)",
        "licence": "CC0 1.0",
        "doi": "10.6084/m9.figshare.c.5779802.v1",
        "kind": "files",
        "files": [
            ("records.tar.gz", "https://ndownloader.figshare.com/files/32630684"),
            ("metadata.csv", "https://ndownloader.figshare.com/files/34793152"),
            ("code.csv", "https://ndownloader.figshare.com/files/32630954"),
        ],
        "download_gb": 2.3,
    },
}

# cache name: (raw folder, builder kind, how to find the builder's input folder)
# "marker" finds the folder holding that file or folder anywhere under the raw folder.
CACHES: dict[str, dict] = {
    "ptbxl": {"raw": "ptbxl", "builder": "ptbxl", "marker": "ptbxl_database.csv"},
    "cpsc_2018": {"raw": "challenge2021", "builder": "wfdb", "path": "training/cpsc_2018"},
    "cpsc_2018_extra": {
        "raw": "challenge2021",
        "builder": "wfdb",
        "path": "training/cpsc_2018_extra",
    },
    "ecg_arrhythmia": {"raw": "ecg_arrhythmia", "builder": "wfdb", "marker": "WFDBRecords"},
    "samitrop": {"raw": "samitrop", "builder": "samitrop", "marker": "exams.hdf5"},
    "cinc2017": {"raw": "cinc2017", "builder": "cinc2017", "marker": "REFERENCE-v3.csv"},
    "georgia": {"raw": "challenge2021", "builder": "wfdb", "path": "training/georgia"},
    "incart": {
        "raw": "challenge2021",
        "builder": "wfdb",
        "path": "training/st_petersburg_incart",
    },
    "code_test": {"raw": "code_test", "builder": "code_test", "marker": "ecg_tracings.hdf5"},
    "sph": {"raw": "sph", "builder": "sph", "marker": "metadata.csv"},
}
for _shard in range(1, 7):
    CACHES[f"code15_s{_shard}"] = {"raw": "code15", "builder": "code15", "marker": "exams.csv"}


def is_built(cache_dir: str | Path, name: str) -> bool:
    """True when both `<name>.npz` and its `.json` sidecar exist (the sidecar is written last)."""
    cache_dir = Path(cache_dir)
    return (cache_dir / f"{name}.npz").exists() and (cache_dir / f"{name}.json").exists()


def raw_sources_for(cache_names) -> list[str]:
    """Raw folders needed to build the given caches (CODE-15 % also needs CODE-test)."""
    cache_names = list(cache_names)
    unknown = [name for name in cache_names if name not in CACHES]
    if unknown:
        raise SystemExit(f"unknown caches {unknown}; choose from {sorted(CACHES)}")
    needed = []
    for name in cache_names:
        raw = CACHES[name]["raw"]
        extra = ["code_test"] if raw == "code15" else []
        for r in [raw, *extra]:
            if r not in needed:
                needed.append(r)
    return needed


def find_marker(root: Path, marker: str) -> Path | None:
    """The shallowest folder under `root` that holds `marker` (a file or folder name).

    `root` and its direct subfolders are tried first, which covers every layout the publishers'
    archives unpack to, so the tens of thousands of record files are normally never walked.
    """
    tops = [root, *sorted(p for p in root.iterdir() if p.is_dir())]
    hits = [top / marker for top in tops if (top / marker).exists()]
    if not hits:
        hits = sorted(root.rglob(marker), key=lambda p: (len(p.parts), str(p)))
    if not hits:
        return None
    return hits[0].parent if hits[0].is_file() else hits[0]


def builder_input(raw_dir: str | Path, cache_name: str) -> Path:
    """The folder the builder for `cache_name` reads, under `raw_dir`; raises if it is absent."""
    entry = CACHES[cache_name]
    root = Path(raw_dir) / entry["raw"]
    if "path" in entry:
        found = root / entry["path"]
        found = found if found.exists() else None
    else:
        found = find_marker(root, entry["marker"]) if root.exists() else None
    if found is None:
        raise FileNotFoundError(
            f"{cache_name}: no input under {root}; run `kardiosense fetch --sources {entry['raw']}`"
        )
    return found
