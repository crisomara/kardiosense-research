"""Freeze a fitted structured model into the JSON contract the reference scorer reads, and write the
fit manifest next to it.

Every number in the contract is read off the fitted estimators, never recomputed. The contract is a
fitted model: it is written to the output folder, never committed. Its SHA-256 and the library
versions go into the manifest so two runs can be compared.
"""

from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from kardiosense_research.models.structured import (
    CONTRACT_VERSION,
    FPG_DIABETES_MMOL,
    REQUIRED_INPUTS,
    StructuredLogistic,
)

MODEL_ID = "clinical_logistic_office_v3"
VERSION = "office_measured_logistic_cvd_death_10y"
PLAUSIBLE = {"age": (18, 100), "systolic_bp": (70, 250), "diastolic_bp": (30, 150), "bmi": (12, 70)}

# Fixed inputs and what the reference scorer returns for them, written into the contract so a port
# of the scorer can be checked without the fitting code.
GOLDEN_INPUTS = {
    "healthy_30F": {
        "age": 30,
        "sex": 0,
        "systolic_bp": 105,
        "diastolic_bp": 65,
        "bmi": 21.0,
        "smoking_current": 0,
        "smoking_ever": 0,
        "diabetes": 0,
    },
    "smoker_35M_150_95": {
        "age": 35,
        "sex": 1,
        "systolic_bp": 150,
        "diastolic_bp": 95,
        "bmi": 27.0,
        "smoking_current": 1,
        "smoking_ever": 1,
        "diabetes": 0,
    },
    "diabetic_55F_by_glucose": {
        "age": 55,
        "sex": 0,
        "systolic_bp": 138,
        "diastolic_bp": 86,
        "bmi": 31.0,
        "smoking_current": 0,
        "smoking_ever": 0,
        "diabetes": 0,
        "fasting_glucose": 8.2,
    },
    "prior_cvd_48M": {
        "age": 48,
        "sex": 1,
        "systolic_bp": 120,
        "diastolic_bp": 78,
        "bmi": 24.0,
        "smoking_current": 0,
        "smoking_ever": 1,
        "diabetes": 0,
        "prior_cvd": 1,
    },
    "missing_diabetes_40F": {
        "age": 40,
        "sex": 0,
        "systolic_bp": 118,
        "diastolic_bp": 76,
        "bmi": 23.0,
        "smoking_current": 0,
        "smoking_ever": 0,
    },
    "clipped_sbp_60M": {
        "age": 60,
        "sex": 1,
        "systolic_bp": 1400,
        "diastolic_bp": 80,
        "bmi": 26.0,
        "smoking_current": 0,
        "smoking_ever": 0,
        "diabetes": 0,
    },
}


def export_contract(calibrated, train_frame, report: dict, horizon_years: float = 10.0) -> dict:
    """The contract for a CalibratedClassifierCV(sigmoid) over `make_logistic`."""
    est = calibrated.calibrated_classifiers_[0]
    pipe, cal = est.estimator, est.calibrators[0]
    design, scaler, lr = (
        pipe.named_steps["design"],
        pipe.named_steps["scale"],
        pipe.named_steps["lr"],
    )
    if type(cal).__name__ != "_SigmoidCalibration":
        raise ValueError("the contract covers the Platt (sigmoid) calibrator only")
    features = list(report["feature_names"])
    cols = list(design.design_columns_)
    inputs = [c for c in cols if c not in ("age_sq_over_100", "log_systolic_bp")]
    flags = [f for f in inputs if set(np.unique(train_frame[f].to_numpy())) <= {0.0, 1.0}]
    # clip ranges: 0.5th to 99.5th percentile of training, widened to a plausible band where narrower
    clip = {}
    for f in inputs:
        if f in flags:
            clip[f] = [0.0, 1.0]
            continue
        lo, hi = np.percentile(train_frame[f].to_numpy(dtype=float), [0.5, 99.5])
        plo, phi = PLAUSIBLE.get(f, (lo, hi))
        clip[f] = [float(min(lo, plo)), float(max(hi, phi))]
    recommended = report["operating_points"]["recommended"]["threshold"]
    return {
        "contract_version": CONTRACT_VERSION,
        "model_id": MODEL_ID,
        "version": VERSION,
        "feature_order": inputs,
        "units": {
            "age": "years",
            "sex": "1 = male, 0 = female",
            "systolic_bp": "mmHg (mean of two seated readings)",
            "diastolic_bp": "mmHg",
            "bmi": "kg/m^2",
            "smoking_current": "0/1",
            "smoking_ever": "0/1 (current or former)",
            "diabetes": "0/1 told by a doctor",
            "fasting_glucose": "mmol/L (optional, not a model input)",
            "prior_cvd": "0/1 (optional, not a model input)",
        },
        "binary_flags": flags,
        "fill_values": {f: float(design.fill_[features.index(f)]) for f in inputs},
        "required_inputs": [f for f in REQUIRED_INPUTS if f in inputs],
        "missing_policy": (
            "a missing input takes fill_values[input] (training-split median) and is listed in filled_inputs. "
            "A missing required input also forces the decision to at least recheck, so an unknown diabetes "
            "or smoking status never reads as healthy."
        ),
        "input_derivations": {
            "diabetes": f"told diabetes, or a measured fasting glucose >= {FPG_DIABETES_MMOL} mmol/L",
            "prior_cvd": (
                "not a model input. A known prior MI, CHD, angina, stroke or heart failure fires the refer rule: "
                "the model is fitted on adults without prevalent CVD and says nothing about secondary prevention"
            ),
        },
        "clip_ranges": clip,
        "clip_policy": "inputs outside clip_ranges are replaced by the nearer bound before scoring and the raw value is logged",
        "design_columns": cols,
        "derived_columns": {
            "age_sq_over_100": "age^2 / 100",
            "log_systolic_bp": "ln(max(systolic_bp, 60))",
        },
        "scaler_mean": {c: float(m) for c, m in zip(cols, scaler.mean_, strict=True)},
        "scaler_scale": {c: float(s) for c, s in zip(cols, scaler.scale_, strict=True)},
        "coefficients": {c: float(b) for c, b in zip(cols, lr.coef_[0], strict=True)},
        "intercept": float(lr.intercept_[0]),
        "logit_formula": "f = intercept + sum_c coefficients[c] * (design[c] - scaler_mean[c]) / scaler_scale[c]",
        "calibrator": {
            "method": "sigmoid (Platt), fitted on the calibration split",
            "a": float(cal.a_),
            "b": float(cal.b_),
            "formula": "p = 1 / (1 + exp(a * f + b))",
        },
        "peer_baseline": {
            **report["peer_baseline"],
            "fitted_on": "NHANES training and calibration splits",
            "formula": "expected = sigmoid(intercept + age*AGE + age_sq_over_100*AGE^2/100 + sex_male*[male])",
        },
        "outputs": {
            "logit": "raw linear predictor f",
            "probability": f"calibrated {horizon_years:.0f}-year CVD-death probability",
            "relative_risk": "probability / expected probability of an age-sex peer (peer_baseline)",
        },
        "operating_points": {
            "recommended_sensitivity_0.80_threshold": recommended,
            "recall_0.70_threshold": report["operating_points"]["recall_0.70_point"]["threshold"],
            "relative_risk_rules": [2.0, 3.0],
        },
        "decision_policy": {
            "refer_probability_threshold": recommended,
            "refer_relative_risk": 3.0,
            "recheck_relative_risk": 2.0,
            "refer": "prior_cvd, or probability >= refer_probability_threshold, or relative_risk >= refer_relative_risk",
            "recheck": "relative_risk >= recheck_relative_risk, or any clipped input, or any missing required input",
            "reassure": "otherwise",
            "note": (
                "the probability threshold was set for sensitivity 0.80 on the NHANES calibration split and does not "
                "transport to a population with a different death rate; the relative-risk rules do not depend on prevalence"
            ),
        },
        "output_policy": {
            "patient_facing": ["decision", "relative_risk", "top_factors"],
            "internal": ["probability", "logit", "peer_expected_probability"],
            "note": "absolute probability is calibrated to US (NHANES) CVD deaths and is not shown as a calibrated risk elsewhere",
        },
        "population": "adults 30-79 without self-reported prevalent CVD",
        "not_modelled": [
            "HIV infection and antiretroviral therapy",
            "family history",
            "rheumatic heart disease",
            "clinic-measurement noise in BP (fitted on rested, averaged readings)",
        ],
        "label": f"cvd_death within {horizon_years:.0f} years, NHANES {_cycle_span(report)} + NCHS Linked Mortality Files 2019",
    }


def _cycle_span(report: dict) -> str:
    used = report["label"]["cycles_used"]
    return f"{used[0][:4]}-{used[-1][-4:]}" if used else "none"


def add_golden_vectors(contract: dict) -> dict:
    ref = StructuredLogistic(contract)
    golden = {}
    for name, raw in GOLDEN_INPUTS.items():
        r = ref.score({k: float(v) for k, v in raw.items()})
        golden[name] = {
            "inputs": raw,
            "logit": r["logit"],
            "probability": r["probability"],
            "relative_risk": r["relative_risk"],
            "decision": r["decision"],
            "rules_fired": r["decision_rules_fired"],
            "missing_required": r["missing_required"],
            "derived_inputs": r["derived_inputs"],
        }
    contract["golden_vectors"] = {
        "note": "reference scorer outputs; a port must match logit and probability to 1e-9 and the decision exactly",
        "cases": golden,
    }
    return contract


def library_versions() -> dict:
    import optuna
    import pandas
    import scipy
    import sklearn

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pandas.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "optuna": optuna.__version__,
    }


def write_outputs(
    result: dict, out_dir: str | Path, horizon_years: float = 10.0
) -> tuple[Path, Path]:
    """Write structured_contract.json and structured_fit_manifest.json; return both paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    contract = add_golden_vectors(
        export_contract(
            result["calibrated"], result["train_frame"], result["report"], horizon_years
        )
    )
    contract_path = out_dir / "structured_contract.json"
    contract_path.write_text(json.dumps(contract, indent=2), encoding="utf-8")
    manifest = {
        "model_id": MODEL_ID,
        "version": VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "training_data": "NHANES (public use) + NCHS public-use Linked Mortality Files, 2019 release",
        "contract_sha256": hashlib.sha256(contract_path.read_bytes()).hexdigest(),
        "library_versions": library_versions(),
        **result["report"],
    }
    manifest_path = out_dir / "structured_fit_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, default=float), encoding="utf-8")
    return contract_path, manifest_path
