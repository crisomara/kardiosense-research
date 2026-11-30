"""Shared fixture: small synthetic caches in the cache-v3.1 format. No real data."""

from __future__ import annotations

import pytest

from kardiosense_research.data import synthetic

TINY_SOURCES = {
    "ptbxl": (24, 3, synthetic.ALL_KNOWN, None),
    "code15_s1": (20, 2, synthetic.CODE15_KNOWN, "code15"),
    "code15_s2": (20, 2, synthetic.CODE15_KNOWN, "code15"),
    "cinc2017": (10, 0, ("AFIB",), None),
    "samitrop": (6, 0, ("CARDIOMYOPATHY",), None),
    "georgia": (24, 0, synthetic.ALL_KNOWN, None),
}
TINY_TRAIN = ["ptbxl", "code15_s1", "code15_s2", "cinc2017", "samitrop"]


@pytest.fixture(scope="session")
def tiny_caches(tmp_path_factory):
    directory = tmp_path_factory.mktemp("caches")
    synthetic.write_synthetic_caches(directory, TINY_SOURCES, seed=3)
    return directory
