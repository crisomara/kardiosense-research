"""Score people with a structured contract written by `structured-fit`.

Input: a JSON object (one person) or a list of objects with any of the eight inputs (age in years,
sex 1 male / 0 female, systolic_bp and diastolic_bp in mmHg, bmi in kg/m^2, smoking_current,
smoking_ever and diabetes as 0/1), plus optionally fasting_glucose in mmol/L and prior_cvd 0/1.

There is no unit check on fasting_glucose: a value in mg/dL (for example 95) is above 7.0 and sets
diabetes to 1. Give it in mmol/L. Unknown keys are refused so a misspelt input is not silently
treated as missing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from kardiosense_research.models.structured import StructuredLogistic

OPTIONAL_INPUTS = ("fasting_glucose", "prior_cvd")
NOTE = (
    "Research output, not a diagnosis. The probability is calibrated to US (NHANES) CVD deaths within 10 "
    "years and does not transport to a population with a different death rate; the relative risk compares "
    "with an age-sex peer fitted on the same NHANES data."
)


def load_scorer(
    contract_path: str | Path, peer_baseline_path: str | Path | None = None
) -> StructuredLogistic:
    peer = (
        json.loads(Path(peer_baseline_path).read_text(encoding="utf-8"))
        if peer_baseline_path
        else None
    )
    if peer is not None:
        missing = [k for k in ("intercept", "age", "age_sq_over_100", "sex_male") if k not in peer]
        if missing:
            raise ValueError(f"peer baseline file lacks {missing}")
    return StructuredLogistic.from_file(contract_path, peer_baseline=peer)


def _as_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def score_one(
    scorer: StructuredLogistic, person: dict[str, Any], threshold: float | None = None
) -> dict[str, Any]:
    allowed = set(scorer.features) | set(OPTIONAL_INPUTS) | {"id"}
    unknown = sorted(set(person) - allowed)
    if unknown:
        raise ValueError(f"unknown input(s) {unknown}; expected some of {sorted(allowed)}")
    raw = {k: _as_float(v) for k, v in person.items() if k != "id"}
    result = scorer.score(raw, threshold=threshold)
    factors = sorted(result["contributions"], key=lambda kv: -abs(kv[1]))
    out = {
        "decision": result["decision"],
        "decision_rules_fired": result["decision_rules_fired"],
        "relative_risk": round(result["relative_risk"], 4),
        "top_factors": [{"input": k, "logit_share": round(v, 4)} for k, v in factors[:3]],
        "internal": {
            "probability": result["probability"],
            "logit": result["logit"],
            "peer_expected_probability": result["peer_expected_probability"],
        },
        "filled_inputs": result["filled_inputs"],
        "missing_required": result["missing_required"],
        "derived_inputs": result["derived_inputs"],
        "guard_events": result["guard_events"],
        "model_id": result["model_id"],
        "version": result["version"],
        "note": NOTE,
    }
    if "id" in person:
        out = {"id": person["id"], **out}
    return out


def score_file(contract_path, input_path, peer_baseline_path=None, threshold=None) -> list[dict]:
    scorer = load_scorer(contract_path, peer_baseline_path)
    payload = json.loads(Path(input_path).read_text(encoding="utf-8"))
    people = payload if isinstance(payload, list) else [payload]
    return [score_one(scorer, person, threshold) for person in people]
