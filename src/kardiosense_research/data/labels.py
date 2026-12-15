"""Label crosswalk v3.1: every source's annotations mapped to the seven output classes.

Classes, in output order: NORM, MI, AFIB, STTC, CD, HYP, CARDIOMYOPATHY (`constants.CLASS_LABELS`).
Every mapper returns `(labels, known)`. `known[j] == 0` means the source says nothing about class j
for that record, so the training loss masks it instead of treating it as a negative.

Changing any mapping here changes the labels stored in every cache. A cache records the crosswalk
version it was built under, and `data.dataset.load_cache` refuses a cache from another version.
"""

from __future__ import annotations

import numpy as np

from kardiosense_research.constants import CLASS_LABELS, CROSSWALK_VERSION

LABEL_CROSSWALK_VERSION = CROSSWALK_VERSION

# SNOMED-CT codes used by the PhysioNet/CinC Challenge 2021 sources (CPSC 2018 and its extra set,
# Georgia, INCART) and by the Chapman-Shaoxing/Ningbo release. The code list follows the
# Challenge's scored and unscored Dx mapping tables. Codes that the Challenge scores as the same
# diagnosis (for example 733534002 and 164909002) are both listed.
SNOMED_TO_CLASS: dict[str, str] = {
    # NORM: a sinus-origin rhythm with no abnormality in any mapped class. Sinus rate variants
    # count as sinus rhythm, as PTB-XL codes its NORM statement together with them.
    "426783006": "NORM",  # sinus rhythm
    "426177001": "NORM",  # sinus bradycardia
    "427084000": "NORM",  # sinus tachycardia
    "427393009": "NORM",  # sinus arrhythmia
    # MI: infarction only. PTB-XL files every ischaemia statement under STTC, so ischaemia
    # codes map to STTC below, not to MI.
    "164865005": "MI",  # myocardial infarction
    "57054005": "MI",  # acute myocardial infarction
    "54329005": "MI",  # anterior myocardial infarction
    "164867002": "MI",  # old myocardial infarction
    # AFIB: atrial fibrillation and atrial flutter. Other supraventricular rhythms are unmapped.
    "164889003": "AFIB",  # atrial fibrillation
    "164890007": "AFIB",  # atrial flutter
    "195080001": "AFIB",  # atrial fibrillation and flutter
    "282825002": "AFIB",  # paroxysmal atrial fibrillation
    "426749004": "AFIB",  # chronic atrial fibrillation
    # STTC: ST and T wave changes, including named ischaemia.
    "413444003": "STTC",  # acute myocardial ischemia
    "164861001": "STTC",  # myocardial ischemia
    "413844008": "STTC",  # chronic myocardial ischemia
    "425419005": "STTC",  # inferior ischaemia
    "425623009": "STTC",  # lateral ischaemia
    "426434006": "STTC",  # anterior ischemia
    "429622005": "STTC",  # st depression
    "164931005": "STTC",  # st elevation
    "164930006": "STTC",  # st interval abnormal
    "164934002": "STTC",  # t wave abnormal
    "59931005": "STTC",  # t wave inversion
    "428750005": "STTC",  # nonspecific st t abnormality
    "55930002": "STTC",  # s t changes
    "111975006": "STTC",  # prolonged qt interval
    "77867006": "STTC",  # decreased qt interval
    # CD: conduction disturbance (AV blocks, bundle branch and fascicular blocks, IVCD,
    # pre-excitation). Axis deviation and paced rhythm are not in PTB-XL's CD superclass, so
    # they map to nothing.
    "270492004": "CD",  # 1st degree av block
    "195042002": "CD",  # 2nd degree av block
    "426183003": "CD",  # mobitz type II av block
    "54016002": "CD",  # mobitz type I (wenckebach) av block
    "27885002": "CD",  # complete heart block
    "233917008": "CD",  # av block (unspecified)
    "164909002": "CD",  # left bundle branch block
    "733534002": "CD",  # complete left bundle branch block (== 164909002)
    "713427006": "CD",  # complete right bundle branch block
    "59118001": "CD",  # right bundle branch block (== 713427006)
    "713426002": "CD",  # incomplete right bundle branch block
    "251120003": "CD",  # incomplete left bundle branch block
    "445118002": "CD",  # left anterior fascicular block
    "445211001": "CD",  # left posterior fascicular block
    "698252002": "CD",  # nonspecific intraventricular conduction disorder
    "74390002": "CD",  # wolff parkinson white pattern
    # HYP: hypertrophy and chamber enlargement (PTB-XL's fifth diagnostic superclass).
    "164873001": "HYP",  # left ventricular hypertrophy
    "89792004": "HYP",  # right ventricular hypertrophy
    "446358003": "HYP",  # right atrial hypertrophy
    "446813000": "HYP",  # left atrial hypertrophy
    "195126007": "HYP",  # atrial hypertrophy
    "266249003": "HYP",  # ventricular hypertrophy
    "67741000119109": "HYP",  # left atrial enlargement
    "253352002": "HYP",  # left atrial abnormality
    "253339007": "HYP",  # right atrial abnormality
    "55827005": "HYP",  # left ventricular high voltage
    "67751000119106": "HYP",  # right atrial high voltage
}

SINUS_RHYTHM_SNOMED_CODES: tuple[str, ...] = (
    "426783006",  # sinus rhythm
    "426177001",  # sinus bradycardia
    "427084000",  # sinus tachycardia
    "427393009",  # sinus arrhythmia
)

# PTB-XL: diagnostic superclasses are read at likelihood >= 100. AFIB and AFLT are rhythm
# statements, which PTB-XL stores with likelihood 0.0 (meaning "not applicable"), so they are read
# at any likelihood.
PTBXL_AFIB_SCP_CODES: tuple[str, ...] = ("AFIB", "AFLT")
PTBXL_DIAGNOSTIC_MIN_LIKELIHOOD = 100.0

# CODE-15 %: six abnormality flags plus normal_ecg. The flags were extracted for every exam, so a
# missing flag is a known negative. MI, STTC, HYP and CARDIOMYOPATHY were never labelled and stay
# unknown. SB and ST are sinus rate variants and map to no class.
CODE15_FLAG_TO_CLASS: dict[str, str] = {
    "AF": "AFIB",
    "1dAVb": "CD",
    "RBBB": "CD",
    "LBBB": "CD",
}
CODE15_KNOWN_CLASSES: tuple[str, ...] = ("NORM", "AFIB", "CD")

# CODE-test: the same six flags, no normal_ecg column. All six flags at zero means "none of these
# six", not a normal ECG, so NORM stays unknown.
CODE_TEST_KNOWN_CLASSES: tuple[str, ...] = ("AFIB", "CD")

# PhysioNet/CinC 2017 (single lead): N normal rhythm, A atrial fibrillation, O other rhythm,
# ~ noisy. A rhythm statement from one lead informs AFIB only; a noisy record is unknown throughout.
CINC2017_KNOWN_CLASSES: tuple[str, ...] = ("AFIB",)

# SPH (Liu et al., Sci Data 2022): AHA/ACC/HRS statement codes. In the `AHA_Code` column ";"
# separates statements and "+" attaches a modifier (codes 308 to 367) to the statement before it.
# Modifiers never change the class.
SPH_AHA_TO_CLASS: dict[str, str] = {
    "1": "NORM",  # normal ECG
    "21": "NORM",  # sinus tachycardia
    "22": "NORM",  # sinus bradycardia
    "23": "NORM",  # sinus arrhythmia
    "155": "NORM",  # early repolarisation, a normal variant
    "50": "AFIB",  # atrial fibrillation
    "51": "AFIB",  # atrial flutter
    "160": "MI",
    "161": "MI",
    "165": "MI",
    "166": "MI",
    "82": "CD",  # prolonged PR (first-degree AV block)
    "83": "CD",
    "84": "CD",
    "85": "CD",
    "86": "CD",
    "87": "CD",
    "88": "CD",
    "101": "CD",
    "102": "CD",
    "104": "CD",
    "105": "CD",
    "106": "CD",
    "108": "CD",  # ventricular preexcitation
    "140": "HYP",  # left atrial enlargement
    "142": "HYP",
    "143": "HYP",
    "153": "HYP",  # ST-T change due to ventricular hypertrophy: secondary to HYP
    "145": "STTC",
    "146": "STTC",
    "147": "STTC",
    "148": "STTC",
    "152": "STTC",
}
# Statements that are real but not one of the classes (axis deviation, low voltage, ectopy,
# short PR, junctional rhythm, AV conduction ratio: 30 31 36 37 54 60 80 81 120 121 125) map to
# nothing, like unmapped SNOMED codes.


def _empty(class_labels: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    return (
        np.zeros(len(class_labels), dtype=np.float32),
        np.zeros(len(class_labels), dtype=np.float32),
        {label: index for index, label in enumerate(class_labels)},
    )


def map_snomed_codes_to_multi_hot(
    codes: list[str], class_labels: tuple[str, ...] = CLASS_LABELS
) -> np.ndarray:
    """A record's SNOMED-CT codes as a multi-hot vector; unmapped codes contribute nothing.

    NORM is exclusive: PTB-XL's NORM means "normal ECG", while 426783006 is the rhythm statement
    "sinus rhythm", which some sources write next to an infarct or a block. A record with any
    other mapped class is therefore not NORM.
    """
    vector = np.zeros(len(class_labels), dtype=np.float32)
    label_to_index = {label: index for index, label in enumerate(class_labels)}
    for code in codes:
        target_class = SNOMED_TO_CLASS.get(code.strip())
        if target_class is not None and target_class in label_to_index:
            vector[label_to_index[target_class]] = 1.0
    if "NORM" in label_to_index and vector.sum() > 1.0 and vector[label_to_index["NORM"]] == 1.0:
        vector[label_to_index["NORM"]] = 0.0
    return vector


def map_snomed_codes_to_labels(
    codes: list[str], class_labels: tuple[str, ...] = CLASS_LABELS
) -> tuple[np.ndarray, np.ndarray]:
    """SNOMED sources are fully annotated, so every class is known and an absent code is a real
    negative. CARDIOMYOPATHY is a known negative for these sources."""
    labels = map_snomed_codes_to_multi_hot(codes, class_labels=class_labels)
    return labels, np.ones(len(class_labels), dtype=np.float32)


def ptbxl_superclass_lookup(scp_statements_rows: dict[str, dict]) -> dict[str, str]:
    """SCP code to diagnostic superclass, for diagnostic statements only (scp_statements.csv rows)."""
    lookup: dict[str, str] = {}
    for code, row in scp_statements_rows.items():
        if float(row.get("diagnostic") or 0) == 1.0 and isinstance(
            row.get("diagnostic_class"), str
        ):
            lookup[code] = row["diagnostic_class"]
    return lookup


def map_ptbxl_scp_to_labels(
    scp_codes: dict[str, float],
    superclass_of: dict[str, str],
    class_labels: tuple[str, ...] = CLASS_LABELS,
) -> tuple[np.ndarray, np.ndarray]:
    """PTB-XL: NORM, MI, STTC, CD and HYP from the diagnostic superclass at likelihood >= 100;
    AFIB from the AFIB and AFLT rhythm statements at any likelihood. Every class is known."""
    labels, _, index = _empty(class_labels)
    for code, likelihood in scp_codes.items():
        if code in PTBXL_AFIB_SCP_CODES:
            if "AFIB" in index:
                labels[index["AFIB"]] = 1.0
            continue
        if float(likelihood) < PTBXL_DIAGNOSTIC_MIN_LIKELIHOOD:
            continue
        superclass = superclass_of.get(code)
        if superclass in index:
            labels[index[superclass]] = 1.0
    return labels, np.ones(len(class_labels), dtype=np.float32)


def map_code15_flags_to_labels(
    row: dict[str, object], class_labels: tuple[str, ...] = CLASS_LABELS
) -> tuple[np.ndarray, np.ndarray]:
    """CODE-15 % exams.csv row (keys 1dAVb, RBBB, LBBB, SB, ST, AF, normal_ecg as booleans)."""
    labels, known, index = _empty(class_labels)
    for flag, target in CODE15_FLAG_TO_CLASS.items():
        if bool(row.get(flag, False)) and target in index:
            labels[index[target]] = 1.0
    if "NORM" in index and bool(row.get("normal_ecg", False)):
        labels[index["NORM"]] = 1.0
    for label in CODE15_KNOWN_CLASSES:
        if label in index:
            known[index[label]] = 1.0
    return labels, known


def map_code_test_flags_to_labels(
    row: dict[str, object], class_labels: tuple[str, ...] = CLASS_LABELS
) -> tuple[np.ndarray, np.ndarray]:
    """CODE-test gold_standard.csv row (keys 1dAVb, RBBB, LBBB, SB, AF, ST).

    Values must already be booleans: the CSV stores "0" and "1" strings, and any non-empty string
    is truthy, so the caller converts.
    """
    labels, known, index = _empty(class_labels)
    for flag, target in CODE15_FLAG_TO_CLASS.items():
        if bool(row.get(flag, False)) and target in index:
            labels[index[target]] = 1.0
    for label in CODE_TEST_KNOWN_CLASSES:
        if label in index:
            known[index[label]] = 1.0
    return labels, known


def map_cinc2017_to_labels(
    rhythm_class: str, class_labels: tuple[str, ...] = CLASS_LABELS
) -> tuple[np.ndarray, np.ndarray]:
    """CinC 2017 REFERENCE class: 'N', 'A', 'O' or '~'."""
    labels, known, index = _empty(class_labels)
    rhythm_class = rhythm_class.strip()
    if rhythm_class == "~" or "AFIB" not in index:
        return labels, known
    known[index["AFIB"]] = 1.0
    if rhythm_class == "A":
        labels[index["AFIB"]] = 1.0
    return labels, known


def map_samitrop_to_labels(
    class_labels: tuple[str, ...] = CLASS_LABELS,
) -> tuple[np.ndarray, np.ndarray]:
    """SaMi-Trop: every record is a confirmed chronic Chagas cardiomyopathy patient and nothing
    else was annotated, so CARDIOMYOPATHY is positive and every other class is unknown.

    The run-4 load rule masks CARDIOMYOPATHY for every source, so under that rule these records
    carry no known label at all. They stay in the training pool so that the split, pos_weight and
    epoch length match the recorded run.
    """
    labels, known, index = _empty(class_labels)
    if "CARDIOMYOPATHY" in index:
        labels[index["CARDIOMYOPATHY"]] = 1.0
        known[index["CARDIOMYOPATHY"]] = 1.0
    return labels, known


def parse_sph_aha_codes(aha_code: str) -> list[str]:
    """Statement codes of one SPH `AHA_Code` string, modifiers dropped.

    "22;23" gives ["22", "23"]; "30+310" gives ["30"]; "145+362;147" gives ["145", "147"].
    """
    statements = []
    for piece in str(aha_code).split(";"):
        primary = piece.split("+")[0].strip()
        if primary:
            statements.append(primary)
    return statements


def map_sph_aha_to_labels(
    aha_code: str, class_labels: tuple[str, ...] = CLASS_LABELS
) -> tuple[np.ndarray, np.ndarray]:
    """SPH `AHA_Code` string. Every record was annotated against the full statement list, so
    every class is known; NORM is exclusive as for the SNOMED sources. A record with no mappable
    statement comes back all zero and fully known; the SPH builder keeps such records by default
    (`keep_unlabelled=True`)."""
    labels, _, index = _empty(class_labels)
    for code in parse_sph_aha_codes(aha_code):
        target = SPH_AHA_TO_CLASS.get(code)
        if target is not None and target in index:
            labels[index[target]] = 1.0
    if "NORM" in index and labels.sum() > 1.0 and labels[index["NORM"]] == 1.0:
        labels[index["NORM"]] = 0.0
    return labels, np.ones(len(class_labels), dtype=np.float32)
