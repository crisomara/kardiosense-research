"""Label crosswalk v3.1: each source's mapping and its `known` mask."""

from __future__ import annotations

import numpy as np

from kardiosense_research.constants import CLASS_LABELS, CROSSWALK_VERSION
from kardiosense_research.data import labels as L

C = {c: i for i, c in enumerate(CLASS_LABELS)}


def _on(vector) -> set[str]:
    return {CLASS_LABELS[i] for i in np.flatnonzero(vector)}


def test_version_and_class_order():
    assert L.LABEL_CROSSWALK_VERSION == CROSSWALK_VERSION == "v3.1"
    assert CLASS_LABELS == ("NORM", "MI", "AFIB", "STTC", "CD", "HYP", "CARDIOMYOPATHY")


def test_snomed_sinus_rate_variants_are_norm_and_all_known():
    for code in L.SINUS_RHYTHM_SNOMED_CODES:
        labels, known = L.map_snomed_codes_to_labels([code])
        assert _on(labels) == {"NORM"} and known.all()


def test_snomed_norm_is_cleared_by_any_other_class():
    labels, _ = L.map_snomed_codes_to_labels(["426783006", "164889003", "59118001"])
    assert _on(labels) == {"AFIB", "CD"}


def test_snomed_ischaemia_is_sttc_not_mi_and_axis_maps_to_nothing():
    labels, _ = L.map_snomed_codes_to_labels(["164861001"])
    assert _on(labels) == {"STTC"}
    labels, known = L.map_snomed_codes_to_labels(["39732003", "10370003"])  # axis, pacing
    assert labels.sum() == 0 and known.all()


def test_ptbxl_afib_at_any_likelihood_and_superclass_at_100():
    superclass_of = L.ptbxl_superclass_lookup(
        {
            "IMI": {"diagnostic": "1.0", "diagnostic_class": "MI"},
            "NORM": {"diagnostic": "1.0", "diagnostic_class": "NORM"},
            "AFIB": {"diagnostic": "", "diagnostic_class": None},
        }
    )
    labels, known = L.map_ptbxl_scp_to_labels({"AFIB": 0.0, "IMI": 100.0}, superclass_of)
    assert _on(labels) == {"AFIB", "MI"} and known.all()
    labels, _ = L.map_ptbxl_scp_to_labels({"IMI": 50.0}, superclass_of)
    assert labels.sum() == 0


def test_code15_flags_and_known_classes():
    row = {"AF": True, "RBBB": True, "normal_ecg": False, "SB": True}
    labels, known = L.map_code15_flags_to_labels(row)
    assert _on(labels) == {"AFIB", "CD"}
    assert _on(known) == {"NORM", "AFIB", "CD"}
    labels, _ = L.map_code15_flags_to_labels({"normal_ecg": True})
    assert _on(labels) == {"NORM"}


def test_code_test_norm_stays_unknown():
    labels, known = L.map_code_test_flags_to_labels({"SB": True, "ST": True})
    assert labels.sum() == 0 and _on(known) == {"AFIB", "CD"}


def test_cinc2017_afib_only_and_noisy_unknown():
    labels, known = L.map_cinc2017_to_labels("A")
    assert _on(labels) == {"AFIB"} and _on(known) == {"AFIB"}
    labels, known = L.map_cinc2017_to_labels("N")
    assert labels.sum() == 0 and _on(known) == {"AFIB"}
    labels, known = L.map_cinc2017_to_labels("~")
    assert known.sum() == 0


def test_samitrop_is_cardiomyopathy_only():
    labels, known = L.map_samitrop_to_labels()
    assert _on(labels) == _on(known) == {"CARDIOMYOPATHY"}


def test_sph_modifiers_dropped_norm_exclusive_and_all_known():
    assert L.parse_sph_aha_codes("145+362;147") == ["145", "147"]
    labels, known = L.map_sph_aha_to_labels("161+332;147")
    assert _on(labels) == {"MI", "STTC"} and known.all()
    labels, _ = L.map_sph_aha_to_labels("22;106")
    assert _on(labels) == {"CD"}
    labels, _ = L.map_sph_aha_to_labels("155")
    assert _on(labels) == {"NORM"}
    labels, known = L.map_sph_aha_to_labels("60+308")
    assert labels.sum() == 0 and known.all()
