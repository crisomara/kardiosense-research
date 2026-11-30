import json
import math
from zlib import crc32

import numpy as np
import pandas as pd
import pytest

from kardiosense_research.cli import main
from kardiosense_research.data import synthetic
from kardiosense_research.data.nhanes import (
    INPUTS,
    build_features,
    hash_in_set,
    label_at_horizon,
    load_lmf,
)
from kardiosense_research.inference.structured import score_file
from kardiosense_research.models.structured import StructuredLogistic, guard_inputs
from kardiosense_research.training import structured_contract, structured_fit


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    out = tmp_path_factory.mktemp("structured")
    result = structured_fit.fit(synthetic.synthetic_cohort(4000, seed=1), C=0.9)
    contract_path, manifest_path = structured_contract.write_outputs(result, out)
    return result, contract_path, manifest_path


def test_guard_clips_coerces_and_passes_missing():
    res = guard_inputs(
        {
            "age": 130.0,
            "systolic_bp": 50.0,
            "smoking_current": 0.7,
            "bmi": None,
            "diabetes": float("nan"),
        },
        {"age": [18, 100], "systolic_bp": [70, 250]},
        ["smoking_current", "diabetes"],
    )
    assert res.values == {
        "age": 100.0,
        "systolic_bp": 70.0,
        "smoking_current": 1.0,
        "bmi": None,
        "diabetes": None,
    }
    assert [e.reason for e in res.events] == [
        "clipped_high",
        "clipped_low",
        "coerced_flag",
    ] and res.clipped


def test_reference_scorer_matches_sklearn(fitted):
    result, contract_path, _ = fitted
    scorer = StructuredLogistic.from_file(contract_path)
    X = result["train_frame"].head(50)[INPUTS].to_numpy(dtype=np.float32)  # the fit's own precision
    p_sklearn = result["calibrated"].predict_proba(X)[:, 1]
    for values, expected in zip(X, p_sklearn, strict=True):
        row = dict(zip(INPUTS, (float(v) for v in values), strict=True))
        assert scorer.score(row)["probability"] == pytest.approx(float(expected), abs=1e-9)


def test_contract_has_no_private_fields_and_golden_vectors_reproduce(fitted):
    _, contract_path, manifest_path = fitted
    contract = json.loads(contract_path.read_text())
    assert not {
        "source_pickle",
        "source_pickle_sha256",
        "pickle_feature_order",
        "peer_baseline_steps",
    } & set(contract)
    assert contract["design_columns"] == INPUTS + ["age_sq_over_100", "log_systolic_bp"]
    scorer = StructuredLogistic(contract)
    for case in contract["golden_vectors"]["cases"].values():
        r = scorer.score({k: float(v) for k, v in case["inputs"].items()})
        assert (
            r["logit"] == pytest.approx(case["logit"], abs=1e-12)
            and r["decision"] == case["decision"]
        )
    manifest = json.loads(manifest_path.read_text())
    assert (
        manifest["split"]["train"] + manifest["split"]["cal"] + manifest["split"]["test"]
        == manifest["label"]["n_training_frame"]
    )


def test_decision_rules(fitted):
    _, contract_path, _ = fitted
    scorer = StructuredLogistic.from_file(contract_path)
    base = {
        "age": 40,
        "sex": 0,
        "systolic_bp": 115,
        "diastolic_bp": 75,
        "bmi": 23,
        "smoking_current": 0,
        "smoking_ever": 0,
        "diabetes": 0,
    }
    assert scorer.score({**base, "prior_cvd": 1})["decision"] == "refer"
    missing = scorer.score({k: v for k, v in base.items() if k != "diabetes"})
    assert missing["missing_required"] == ["diabetes"] and missing["decision"] in (
        "recheck",
        "refer",
    )
    by_glucose = scorer.score({**base, "fasting_glucose": 7.4})
    assert by_glucose["derived_inputs"] == ["diabetes<-fasting_glucose"]
    clipped = scorer.score({**base, "systolic_bp": 1400})
    assert (
        clipped["decision"] in ("recheck", "refer")
        and clipped["guard_events"][0]["reason"] == "clipped_high"
    )
    assert scorer.decide(0.0, 1.0, [], [], False, threshold=0.5) == ("reassure", [])


def test_structured_predict_refuses_unknown_inputs(fitted, tmp_path, capsys):
    _, contract_path, _ = fitted
    good = tmp_path / "one.json"
    good.write_text(
        json.dumps(
            {
                "id": "a",
                "age": 50,
                "sex": 1,
                "systolic_bp": 140,
                "diastolic_bp": 90,
                "bmi": 28,
                "smoking_current": 1,
                "smoking_ever": 1,
                "diabetes": 0,
            }
        )
    )
    assert score_file(contract_path, good)[0]["id"] == "a"
    assert main(["structured-predict", "--contract", str(contract_path), "--input", str(good)]) == 0
    assert '"decision"' in capsys.readouterr().out
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"age": 50, "sbp": 140}))
    with pytest.raises(ValueError, match="unknown input"):
        score_file(contract_path, bad)


def test_crc32_split_is_the_int64_buffer_hash():
    ids = np.array([41475, 41476, 51624, 62161, 73557])
    expected = [crc32(np.int64(i).tobytes()) & 0xFFFFFFFF < 0.15 * 2**32 for i in ids]
    assert hash_in_set(ids, 0.15).tolist() == expected
    big = np.arange(10_000, 30_000)
    assert abs(hash_in_set(big, 0.15).mean() - 0.15) < 0.01


def test_label_at_horizon_drops_censored_and_short_cycles():
    cohort = pd.DataFrame(
        {
            "cycle": ["a"] * 4 + ["b"] * 2,
            "cvd_death": [True, False, False, False, True, False],
            "mortstat": [1, 1, 0, 0, 1, 0],
            "permth_exm": [50, 60, 130, 100, 20, 30],
        }
    )
    labelled, report = label_at_horizon(cohort, 10)
    # cycle a: CVD death (1), competing death (0), followed past 10 years (0), censored at 100 months (dropped: 25 %)
    assert report["cycles_excluded_short_followup"] == ["a", "b"] and labelled.empty
    labelled, report = label_at_horizon(cohort, 10, max_censored_fraction=0.5)
    assert (
        labelled["label"].tolist() == [1, 0, 0, 1]
        and report["n_competing_deaths_as_negatives"] == 1
    )


def test_lmf_fixed_width_and_feature_build(tmp_path):
    line = "000123" + " " * 8 + "1" + "1" + "001" + "0" + "1" + " " * 21 + "120" + "118"
    path = tmp_path / "lmf.dat"
    path.write_text(line + "\n")
    row = load_lmf(path).iloc[0]
    assert (
        row["seqn"],
        row["eligstat"],
        row["mortstat"],
        row["ucod_leading"],
        row["permth_exm"],
    ) == (123, 1, 1, 1, 118)
    assert bool(row["cvd_death"])
    raw = pd.DataFrame(
        {
            "SEQN": [1.0],
            "cycle": ["x"],
            "RIDAGEYR": [50],
            "RIAGENDR": [2],
            "BPXSY1": [130],
            "BPXSY2": [126],
            "BPXDI1": [5.4e-79],
            "BPXDI2": [80],
            "BMXBMI": [27.5],
            "DIQ010": [1],
            "SMQ020": [1],
            "SMQ040": [3],
            "MCQ160C": [1],
        }
    )
    f = build_features(raw).iloc[0]
    assert (f["sex"], f["systolic_bp"], f["diastolic_bp"], f["diabetes"]) == (0.0, 128.0, 80.0, 1.0)
    assert (f["smoking_current"], f["smoking_ever"], f["prevalent_cvd"]) == (0.0, 1.0, 1)
    assert not math.isnan(f["bmi"])
