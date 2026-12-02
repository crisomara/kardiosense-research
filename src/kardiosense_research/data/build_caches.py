"""Build the run-4 caches from the raw downloads, one `<cache dir>/<name>.npz` per source.

A cache whose `.npz` and `.json` sidecar both exist is skipped, so a rerun resumes. CODE-test is
built before the CODE-15 % shards, which drop any exam that matches a CODE-test tracing.

Run-4 builder settings: PTB-XL drops records with no positive label; SPH keeps them; every
CODE-15 % shard is deduplicated against CODE-test. After a build, compare each sidecar's
`n_records` with `configs/run4.json` `expected.cache_records` (`kardiosense check` does this).
"""

from __future__ import annotations

import os
from pathlib import Path

from kardiosense_research.data.build_hdf5 import (
    build_code15_shards,
    build_code_test_cache,
    build_samitrop_cache,
    build_sph_cache,
)
from kardiosense_research.data.build_wfdb import (
    build_cinc2017_cache,
    build_ptbxl_cache,
    build_wfdb_cache,
)
from kardiosense_research.data.cache_writer import SPILL_DIR_ENV
from kardiosense_research.data.sources import CACHES, builder_input, is_built


def build_one(name: str, raw_dir: Path, cache_dir: Path) -> Path:
    """Build one cache from its raw folder."""
    entry = CACHES[name]
    out = cache_dir / f"{name}.npz"
    source_dir = builder_input(raw_dir, name)
    kind = entry["builder"]
    if kind == "wfdb":
        return build_wfdb_cache(source_dir, out, source=name)
    if kind == "ptbxl":
        return build_ptbxl_cache(source_dir, out)
    if kind == "cinc2017":
        return build_cinc2017_cache(source_dir, out)
    if kind == "samitrop":
        return build_samitrop_cache(source_dir, out)
    if kind == "code_test":
        return build_code_test_cache(source_dir, out)
    if kind == "sph":
        return build_sph_cache(source_dir, out)
    raise ValueError(f"{name}: unknown builder {kind!r}")


def build_caches(raw_dir, cache_dir, names, scratch: str | Path | None = None) -> list[Path]:
    """Build every named cache that is not built yet; returns the cache paths."""
    raw_dir, cache_dir = Path(raw_dir), Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    if scratch is not None:
        os.environ[SPILL_DIR_ENV] = str(scratch)
    unknown = [n for n in names if n not in CACHES]
    if unknown:
        raise SystemExit(f"unknown caches {unknown}; choose from {sorted(CACHES)}")
    shards = [n for n in names if CACHES[n]["builder"] == "code15"]
    order = [n for n in names if n == "code_test"] + [
        n for n in names if n != "code_test" and n not in shards
    ]
    written = []
    for name in order:
        if is_built(cache_dir, name):
            print(f"[skip] {name} already built")
        else:
            print(f"[build] {name}", flush=True)
            build_one(name, raw_dir, cache_dir)
        written.append(cache_dir / f"{name}.npz")
    if shards:
        code_test_hdf5 = builder_input(raw_dir, "code_test") / "ecg_tracings.hdf5"
        written += build_code15_shards(
            builder_input(raw_dir, "code15_s1"), cache_dir, code_test_hdf5, shards=shards
        )
    return written
