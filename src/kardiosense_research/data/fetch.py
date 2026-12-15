"""Download the public ECG datasets into `<raw dir>/<source>/`, resumably.

- Single files (PhysioNet zips, figshare files): HTTP with Range resume and retries.
- Zenodo records: the file list and MD5 sums come from the Zenodo API; a file counts as done only
  when its MD5 matches. A file with a wrong checksum is deleted and fetched again.
- PhysioNet folders (Challenge 2021): `wget -r -N -c -np`, as PhysioNet documents. wget must be
  installed (the Docker image has it). A folder that wget finished is marked `.mirrored` and is
  not walked again.

Zip and tar archives are unpacked in place and then deleted, and a `.extracted` marker is left so a
rerun skips them. An archive that cannot be read is deleted, so the next run fetches it again.
CODE-15 % zips are kept: the shard builder reads one part at a time.
Rerun the same command after an interruption; finished files are skipped. A source that finished
is marked `.fetched` and a rerun does not contact its server again.
"""

from __future__ import annotations

import fnmatch
import hashlib
import http.client
import json
import shutil
import subprocess
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from kardiosense_research.data.sources import RAW_SOURCES

CHUNK = 1 << 20
USER_AGENT = {"User-Agent": "kardiosense-research-fetch/4.0"}
ZENODO_API = "https://zenodo.org/api/records/{record}"
# A retry cannot help with these: the file is not at the address in sources.py.
FATAL_HTTP_STATUS = frozenset({400, 401, 403, 404, 410})
FETCHED_MARKER = ".fetched"  # written in `<raw dir>/<source>/` when the whole source is there


def _get(url: str, headers: dict | None = None, timeout: int = 120):
    # URLs come from the fixed table in sources.py and the Zenodo API, never from user input.
    if not url.startswith("https://"):
        raise ValueError(f"refusing a non-https URL: {url}")
    request = urllib.request.Request(url, headers={**USER_AGENT, **(headers or {})})  # noqa: S310
    return urllib.request.urlopen(request, timeout=timeout)  # noqa: S310


def file_digest(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, target: Path, size: int | None = None, retries: int = 8) -> None:
    """Fetch `url` to `target` through `<target>.part`, resuming the partial file on each retry.

    A transfer that ends before the length the server announced counts as a failed attempt, so a
    dropped connection is resumed rather than kept as a truncated file.
    """
    target = Path(target)
    if target.exists() and target.stat().st_size > 0:
        if size is None or target.stat().st_size == size:
            print(f"  ok       {target.name}", flush=True)
            return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        try:
            headers = {"Range": f"bytes={have}-"} if have else {}
            with _get(url, headers) as response, open(part, "ab" if have else "wb") as out:
                if have and response.status != 206:  # the server ignored the Range header
                    out.seek(0)
                    out.truncate()
                    have = 0
                length = response.headers.get("Content-Length")
                expected = have + int(length) if length else None
                t0, done = time.time(), have
                for chunk in iter(lambda r=response: r.read(CHUNK), b""):
                    out.write(chunk)
                    done += len(chunk)
                    if time.time() - t0 > 30:
                        print(f"  {target.name}: {done / 1e9:.2f} GB", flush=True)
                        t0 = time.time()
            if expected is not None and done < expected:
                raise http.client.IncompleteRead(b"", expected - done)
            break
        except urllib.error.HTTPError as error:
            if error.code == 416 and have:  # range not satisfiable: the part file is complete
                break
            if error.code in FATAL_HTTP_STATUS:
                raise RuntimeError(f"{url}: HTTP {error.code}, not retried") from error
            wait = min(60, 2**attempt)
            print(f"  retry {attempt}/{retries} for {target.name} in {wait}s: {error}", flush=True)
            time.sleep(wait)
        except (OSError, http.client.HTTPException) as error:  # dropped or cut-short transfer
            wait = min(60, 2**attempt)
            print(
                f"  retry {attempt}/{retries} for {target.name} in {wait}s: {error!r}", flush=True
            )
            time.sleep(wait)
    else:
        raise RuntimeError(f"could not download {url} after {retries} attempts")
    if size is not None and part.stat().st_size != size:
        got = part.stat().st_size
        part.unlink()  # a part file of the wrong length cannot be resumed
        raise RuntimeError(f"{target.name}: got {got} bytes, expected {size}; run fetch again")
    part.replace(target)
    print(f"  done     {target.name} ({target.stat().st_size / 1e9:.2f} GB)", flush=True)


def zenodo_files(record: str, retries: int = 6) -> list[dict]:
    """Name, size, checksum and URL of every file of a Zenodo record, from the Zenodo API."""
    for attempt in range(1, retries + 1):
        try:
            with _get(ZENODO_API.format(record=record), timeout=60) as response:
                payload = json.load(response)
            break
        except (OSError, http.client.HTTPException, ValueError) as error:
            if attempt == retries:
                raise RuntimeError(f"could not list Zenodo record {record}: {error!r}") from error
            wait = min(60, 2**attempt)
            print(
                f"  retry {attempt}/{retries} for the Zenodo file list in {wait}s: {error!r}",
                flush=True,
            )
            time.sleep(wait)
    files = []
    for f in payload["files"]:
        algo, digest = f["checksum"].split(":", 1)
        files.append(
            {
                "name": f["key"],
                "size": int(f["size"]),
                "algo": algo,
                "digest": digest,
                "url": f["links"]["self"],
            }
        )
    return sorted(files, key=lambda f: f["name"])


def fetch_zenodo(record: str, dest: Path, only: list[str] | None = None) -> list[Path]:
    """Every file of a Zenodo record (or those matching `only`), checksum-verified."""
    files = zenodo_files(record)
    if only:
        files = [f for f in files if any(fnmatch.fnmatch(f["name"], p) for p in only)]
    print(
        f"Zenodo {record}: {len(files)} file(s), {sum(f['size'] for f in files) / 1e9:.2f} GB",
        flush=True,
    )
    out = []
    for f in files:
        target = dest / f["name"]
        if target.with_name(target.name + ".extracted").exists():
            out.append(target)  # downloaded, verified and unpacked on an earlier run
            continue
        verified = target.with_name(target.name + ".verified")
        for _ in range(2):
            if not (target.exists() and verified.exists()):
                download(f["url"], target, size=f["size"])
                if file_digest(target, f["algo"]) != f["digest"]:
                    print(
                        f"  checksum mismatch for {f['name']}: deleting it and fetching again",
                        flush=True,
                    )
                    target.unlink()
                    continue
                verified.write_text(f"{f['algo']}:{f['digest']}\n", encoding="utf-8")
            break
        else:
            raise RuntimeError(f"{f['name']}: checksum failed twice")
        out.append(target)
    return out


def fetch_physionet_folders(base: str, folders: list[str], dest: Path) -> None:
    """Mirror PhysioNet folders with wget (`-N` skips unchanged files, `-c` resumes partial ones).

    A folder that wget finished gets a `<folder>.mirrored` marker in `dest`. Without it a rerun
    would ask the server about every file again: two files for each of about 20,700 records in
    the four Challenge 2021 folders.
    """
    dest = Path(dest)
    pending = [
        (folder, dest / (folder.strip("/").replace("/", "_") + ".mirrored")) for folder in folders
    ]
    pending = [(folder, marker) for folder, marker in pending if not marker.exists()]
    if not pending:
        print("  ok       every folder is mirrored", flush=True)
        return
    wget = shutil.which("wget")
    if wget is None:
        raise RuntimeError(
            "wget is needed for the PhysioNet folders (it is installed in the Docker image)"
        )
    cut = len([p for p in base.split("/")[3:] if p])  # files/<project>/<version>
    for folder, marker in pending:
        command = [
            wget,
            "-r",
            "-N",
            "-c",
            "-np",
            "-nH",
            f"--cut-dirs={cut}",
            "-R",
            "index.html*",
            "--tries=20",
            "--waitretry=10",
            "-P",
            str(dest),
            base + folder,
        ]
        print(">>", " ".join(command), flush=True)
        if subprocess.call(command) != 0:  # noqa: S603 - fixed argument list, no shell
            raise RuntimeError(f"wget failed for {base + folder}; rerun to resume")
        marker.write_text("done\n", encoding="utf-8")


def extract(archive: Path) -> None:
    """Unpack a .zip or .tar(.gz) next to itself, then delete it and leave a marker.

    An archive that cannot be read (a download cut short on a server that announces no length) is
    deleted, so the next run downloads it again instead of failing on the same file.
    """
    marker = archive.with_name(archive.name + ".extracted")
    if marker.exists():
        return
    print(f"  extracting {archive.name}", flush=True)
    try:
        if archive.suffix == ".zip":
            with zipfile.ZipFile(archive) as z:
                z.extractall(archive.parent)  # noqa: S202 - archive from the dataset publisher
        else:
            with tarfile.open(archive) as t:  # handles both gzip and the plain tar SPH ships
                if hasattr(tarfile, "data_filter"):  # Python 3.11.4 and later
                    t.extractall(archive.parent, filter="data")
                else:
                    t.extractall(archive.parent)  # noqa: S202 - archive from the dataset publisher
    except (zipfile.BadZipFile, tarfile.TarError, EOFError) as error:
        archive.unlink()
        raise RuntimeError(
            f"{archive.name} is not a complete archive ({error}); deleted, run fetch again"
        ) from error
    marker.write_text("done\n", encoding="utf-8")
    archive.unlink()


def fetch_source(name: str, raw_dir: str | Path) -> Path:
    """Download one raw source (a key of `RAW_SOURCES`) into `<raw_dir>/<name>/`.

    A source that finished is marked with a `.fetched` file and is skipped on a rerun without
    contacting any server. Delete that file to fetch the source again.
    """
    entry = RAW_SOURCES[name]
    dest = Path(raw_dir) / name
    dest.mkdir(parents=True, exist_ok=True)
    finished = dest / FETCHED_MARKER
    if finished.exists():
        print(f"== {name}: already fetched (delete {finished} to fetch it again)", flush=True)
        return dest
    size = f"about {entry['download_gb']} GB" if entry["download_gb"] else "size not listed"
    print(f"== {name}: {entry['title']} ({entry['licence']}), {size}", flush=True)
    if entry["kind"] == "files":
        for filename, url in entry["files"]:
            target = dest / filename
            if target.with_name(target.name + ".extracted").exists():
                continue
            download(url, target)
            if filename.endswith((".zip", ".tar.gz", ".tar")):
                extract(target)
    elif entry["kind"] == "zenodo":
        for target in fetch_zenodo(entry["record"], dest):
            if entry.get("extract") and target.suffix == ".zip":
                extract(target)
    elif entry["kind"] == "physionet_folders":
        fetch_physionet_folders(entry["base"], entry["folders"], dest)
    else:
        raise ValueError(f"unknown source kind {entry['kind']!r}")
    finished.write_text("done\n", encoding="utf-8")
    return dest


def fetch_all(raw_dir: str | Path, names: list[str] | None = None) -> list[Path]:
    names = list(RAW_SOURCES) if not names else names
    unknown = [n for n in names if n not in RAW_SOURCES]
    if unknown:
        raise SystemExit(f"unknown sources {unknown}; choose from {sorted(RAW_SOURCES)}")
    return [fetch_source(name, raw_dir) for name in names]
