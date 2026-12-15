"""NHANES 1999-2014 office measurements joined to the NCHS public-use Linked Mortality Files (2019).

Six NHANES files per cycle (DEMO, BPX, BMX, DIQ, SMQ, MCQ) plus one Linked Mortality File (LMF) per
cycle give every input of the structured model, the prevalent-CVD exclusion and the outcome.

Inputs (`build_features`): age (RIDAGEYR), sex (1 male, RIAGENDR == 1), systolic and diastolic blood
pressure (mean of readings 1 and 2; a diastolic reading below 30 mmHg is treated as missing first,
because the SAS transport reader returns recorded zeros as tiny positive numbers), BMI (BMXBMI),
current smoking (SMQ020 == 1 and SMQ040 in {1, 2}), ever smoking (SMQ020 == 1), diabetes (DIQ010 ==
1). `prevalent_cvd` is any of MCQ160B to MCQ160F == 1 (heart failure, CHD, angina, heart attack,
stroke); it is used to exclude rows, never as an input.

LMF layout (fixed width, from the NCHS read-in program for the 2019 release): seqn cols 1-6,
eligstat col 15, mortstat col 16, ucod_leading cols 17-19, diabetes col 20, hyperten col 21,
permth_int cols 43-45, permth_exm cols 46-48. CVD death is mortstat 1 with ucod_leading 1 (diseases
of heart) or 5 (cerebrovascular).
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from importlib import resources
from pathlib import Path
from zlib import crc32

import numpy as np
import pandas as pd

CDC_BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{file}.xpt"
LMF_BASE = (
    "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/"
    "NHANES_{cycle}_MORT_2019_PUBLIC.dat"
)

# cycle key, year in the CDC URL, file suffix ("" for 1999-2000)
CYCLES: tuple[tuple[str, str, str], ...] = (
    ("1999_2000", "1999", ""),
    ("2001_2002", "2001", "_B"),
    ("2003_2004", "2003", "_C"),
    ("2005_2006", "2005", "_D"),
    ("2007_2008", "2007", "_E"),
    ("2009_2010", "2009", "_F"),
    ("2011_2012", "2011", "_G"),
    ("2013_2014", "2013", "_H"),
)
FILE_STEMS = ("DEMO", "BPX", "BMX", "DIQ", "SMQ", "MCQ")
INPUTS = [
    "age",
    "sex",
    "systolic_bp",
    "diastolic_bp",
    "bmi",
    "smoking_current",
    "smoking_ever",
    "diabetes",
]
REQUIRED = ["age", "sex", "systolic_bp", "diastolic_bp", "bmi", "smoking_current", "diabetes"]

_COLSPECS = [(0, 6), (14, 15), (15, 16), (16, 19), (19, 20), (20, 21), (42, 45), (45, 48)]
_NAMES = [
    "seqn",
    "eligstat",
    "mortstat",
    "ucod_leading",
    "diabetes",
    "hyperten",
    "permth_int",
    "permth_exm",
]
CVD_UCOD_CODES = frozenset({1, 5})


def expected_files() -> dict[str, dict]:
    text = (
        resources.files("kardiosense_research")
        .joinpath("configs", "nhanes_files.json")
        .read_text(encoding="utf-8")
    )
    return json.loads(text)["files"]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _download(url: str, target: Path, check_xpt: bool, retries: int = 5) -> None:
    last = None
    for attempt in range(retries):
        try:
            # url is built from the fixed https CDC templates above, never from user input
            with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310
                content = response.read()
            if check_xpt and not content.startswith(b"HEADER RECORD"):
                raise ValueError(
                    f"{url} did not return a SAS transport file (got {content[:40]!r})"
                )
            tmp = target.with_suffix(target.suffix + ".part")
            tmp.write_bytes(content)
            tmp.replace(target)
            return
        except (OSError, ValueError) as error:
            last = error
            time.sleep(min(60, 5 * 2**attempt))
    raise RuntimeError(f"could not download {url} after {retries} attempts: {last}")


def fetch(root: str | Path, cycles=CYCLES) -> list[str]:
    """Download the NHANES and LMF files into `root/<cycle>/` and `root/lmf/` (files already present are kept).

    Returns warnings for files whose SHA-256 differs from `configs/nhanes_files.json`.
    """
    root = Path(root)
    expected = expected_files()
    warnings = []
    for cycle, year, suffix in cycles:
        folder = root / cycle
        folder.mkdir(parents=True, exist_ok=True)
        for stem in FILE_STEMS:
            target = folder / f"{stem}{suffix}.xpt"
            if not target.exists() or target.stat().st_size == 0:
                _download(
                    CDC_BASE.format(year=year, file=f"{stem}{suffix}"), target, check_xpt=True
                )
            warnings += _check(target, f"{cycle}/{target.name}", expected)
        lmf = root / "lmf" / f"NHANES_{cycle}_MORT_2019_PUBLIC.dat"
        lmf.parent.mkdir(parents=True, exist_ok=True)
        if not lmf.exists() or lmf.stat().st_size == 0:
            _download(LMF_BASE.format(cycle=cycle), lmf, check_xpt=False)
        warnings += _check(lmf, f"lmf/{lmf.name}", expected)
    return warnings


def _check(path: Path, key: str, expected: dict) -> list[str]:
    want = expected.get(key)
    if want is None or _sha256(path) == want["sha256"]:
        return []
    return [
        f"{key}: SHA-256 differs from the file the published results used (CDC may have re-released it)"
    ]


def _read_xpt(path: Path, cols: list[str]) -> pd.DataFrame:
    frame = pd.read_sas(path, format="xport")
    keep = ["SEQN"] + [c for c in cols if c in frame.columns]
    frame = frame[keep].copy()
    frame["SEQN"] = frame["SEQN"].astype("int64")
    return frame


def load_cycle_raw(root: Path, cycle: str, suffix: str) -> pd.DataFrame:
    folder = Path(root) / cycle
    parts = [
        _read_xpt(folder / f"DEMO{suffix}.xpt", ["RIDAGEYR", "RIAGENDR"]),
        _read_xpt(folder / f"BPX{suffix}.xpt", ["BPXSY1", "BPXSY2", "BPXDI1", "BPXDI2"]),
        _read_xpt(folder / f"BMX{suffix}.xpt", ["BMXBMI"]),
        _read_xpt(folder / f"DIQ{suffix}.xpt", ["DIQ010"]),
        _read_xpt(folder / f"SMQ{suffix}.xpt", ["SMQ020", "SMQ040"]),
        _read_xpt(
            folder / f"MCQ{suffix}.xpt", ["MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F"]
        ),
    ]
    merged = parts[0]
    for part in parts[1:]:
        merged = merged.merge(part, on="SEQN", how="left")
    merged["cycle"] = cycle
    return merged


def _num(raw: pd.DataFrame, col: str) -> pd.Series:
    return (
        pd.to_numeric(raw[col], errors="coerce")
        if col in raw.columns
        else pd.Series(np.nan, index=raw.index)
    )


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw NHANES variables -> the eight model inputs, `prevalent_cvd`, `seqn` and `cycle`."""
    out = pd.DataFrame(index=raw.index)
    out["seqn"] = raw["SEQN"].astype("int64")
    out["cycle"] = raw["cycle"]
    out["age"] = _num(raw, "RIDAGEYR")
    out["sex"] = (_num(raw, "RIAGENDR") == 1).astype(float)
    sbp1, sbp2 = _num(raw, "BPXSY1"), _num(raw, "BPXSY2")
    dbp1, dbp2 = _num(raw, "BPXDI1"), _num(raw, "BPXDI2")
    dbp1 = dbp1.where(dbp1 >= 30)
    dbp2 = dbp2.where(dbp2 >= 30)
    out["systolic_bp"] = pd.concat([sbp1, sbp2], axis=1).mean(axis=1)
    out["diastolic_bp"] = pd.concat([dbp1, dbp2], axis=1).mean(axis=1)
    out["bmi"] = _num(raw, "BMXBMI")
    out["diabetes"] = (_num(raw, "DIQ010") == 1).astype(float)
    smq020, smq040 = _num(raw, "SMQ020"), _num(raw, "SMQ040")
    out["smoking_current"] = ((smq020 == 1) & smq040.isin([1, 2])).astype(float)
    out["smoking_ever"] = (smq020 == 1).astype(float)
    flags = pd.DataFrame(
        {
            c: (_num(raw, c) == 1).astype(float)
            for c in ("MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F")
        }
    )
    out["prevalent_cvd"] = flags.max(axis=1).astype(int)
    return out


def load_lmf(path: Path) -> pd.DataFrame:
    """One cycle's LMF with `cvd_death` derived (missing where mortstat is missing)."""
    frame = pd.read_fwf(
        path, colspecs=_COLSPECS, names=_NAMES, na_values=["", "."], dtype={"seqn": "int64"}
    )
    for col in _NAMES[1:]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    cvd_death = ((frame["mortstat"] == 1) & frame["ucod_leading"].isin(CVD_UCOD_CODES)).astype(
        "boolean"
    )
    frame["cvd_death"] = cvd_death.mask(frame["mortstat"].isna())
    return frame


def build_cohort(
    root: str | Path, cycles=CYCLES, age_range: tuple[int, int] = (30, 79)
) -> tuple[pd.DataFrame, dict]:
    """Inputs for every cycle joined to mortality: eligstat 1, age in range, required inputs and follow-up present."""
    root = Path(root)
    frames, report = [], {"cycles": {}}
    for cycle, _, suffix in cycles:
        feats = build_features(load_cycle_raw(root, cycle, suffix))
        lmf = load_lmf(root / "lmf" / f"NHANES_{cycle}_MORT_2019_PUBLIC.dat")
        joined = feats.merge(
            lmf[["seqn", "eligstat", "mortstat", "ucod_leading", "cvd_death", "permth_exm"]],
            on="seqn",
            how="left",
        )
        n_all = len(joined)
        joined = joined[joined["eligstat"] == 1]
        n_elig = len(joined)
        joined = joined[(joined["age"] >= age_range[0]) & (joined["age"] <= age_range[1])]
        n_age = len(joined)
        joined = joined.dropna(subset=REQUIRED)
        n_req = len(joined)
        joined = joined[joined["permth_exm"].notna()]
        report["cycles"][cycle] = {
            "n_raw": n_all,
            "n_mortality_eligible": n_elig,
            "n_in_age_range": n_age,
            "n_required_inputs_present": n_req,
            "n_with_followup": int(len(joined)),
        }
        frames.append(joined)
    cohort = pd.concat(frames, ignore_index=True)
    cohort["cvd_death"] = cohort["cvd_death"].astype(bool)
    report["n_total"] = int(len(cohort))
    return cohort, report


def label_at_horizon(
    cohort: pd.DataFrame,
    horizon_years: float,
    outcome: str = "cvd_death",
    max_censored_fraction: float = 0.10,
) -> tuple[pd.DataFrame, dict]:
    """Binary label `outcome within horizon`, with censoring explicit.

    1: died of the outcome within the horizon. 0: followed alive past the horizon, or died of another
    cause within it (a competing death is a real non-event). Alive but followed for less than the
    horizon: unknown, dropped. A cycle whose censored share exceeds `max_censored_fraction` is
    dropped whole, so a short-follow-up cycle cannot enter as a case series of its deaths.
    """
    months = horizon_years * 12
    event = cohort[outcome].astype(bool) & (cohort["permth_exm"] <= months)
    known_negative = cohort["permth_exm"] > months
    dead_other_within = (
        (cohort["mortstat"] == 1) & ~cohort[outcome].astype(bool) & (cohort["permth_exm"] <= months)
    )
    keep = event | known_negative | dead_other_within

    censored_share = (~keep).groupby(cohort["cycle"]).mean()
    excluded_cycles = sorted(censored_share[censored_share > max_censored_fraction].index.tolist())
    keep = keep & ~cohort["cycle"].isin(excluded_cycles)

    labelled = cohort[keep].copy()
    labelled["label"] = event[keep].astype(int)
    return labelled, {
        "horizon_years": horizon_years,
        "outcome": outcome,
        "n_input": int(len(cohort)),
        "n_labelled": int(len(labelled)),
        "cycles_used": sorted(labelled["cycle"].unique().tolist()),
        "cycles_excluded_short_followup": excluded_cycles,
        "censored_share_by_cycle": {k: round(float(v), 4) for k, v in censored_share.items()},
        "n_events": int(labelled["label"].sum()),
        "n_competing_deaths_as_negatives": int((dead_other_within & keep).sum()),
    }


def hash_in_set(ids, ratio: float) -> np.ndarray:
    """True where crc32 of the id's 8-byte little-endian int64 buffer falls below ratio * 2**32.

    Deterministic: the same id always lands on the same side, on any machine.
    """
    return np.array([crc32(np.int64(i)) & 0xFFFFFFFF < ratio * 2**32 for i in ids])
