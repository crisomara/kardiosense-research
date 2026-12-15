"""Reference scorer for the structured office model, in plain Python (no numpy, no scikit-learn).

The model is a calibrated logistic regression on eight office inputs: age, sex, systolic and
diastolic blood pressure, BMI, current smoking, ever smoking and diabetes. Its fitted numbers live
in a JSON contract written by `training.structured_fit` (contract_version "2"):

  feature_order      the raw inputs, in order
  fill_values        training-split median per input, used when an input is missing
  clip_ranges        [low, high] per input; values outside are moved to the nearer bound
  design_columns     the raw inputs plus age_sq_over_100 = age^2 / 100 and
                     log_systolic_bp = ln(max(SBP, 60))
  scaler_mean/scale  StandardScaler statistics per design column
  coefficients       logistic coefficients per standardised design column, and intercept
  calibrator         Platt sigmoid (a, b): p = 1 / (1 + exp(a * f + b)), f the raw logit
  peer_baseline      logistic on age, age^2/100 and sex, for the relative risk
  decision_policy    the refer / recheck / reassure rules

Order of one prediction: derive inputs (a fasting glucose of 7.0 mmol/L or more counts as diabetes)
then guard (clip, coerce flags) then fill missing inputs then score then decide.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CONTRACT_VERSION = "2"
FPG_DIABETES_MMOL = 7.0
REQUIRED_INPUTS = [
    "age",
    "sex",
    "systolic_bp",
    "diastolic_bp",
    "bmi",
    "smoking_current",
    "smoking_ever",
    "diabetes",
]


@dataclass
class GuardEvent:
    feature: str
    raw: float
    used: float
    reason: str  # "clipped_low" | "clipped_high" | "coerced_flag"


@dataclass
class GuardResult:
    values: dict[str, float | None]
    events: list[GuardEvent] = field(default_factory=list)

    @property
    def clipped(self) -> bool:
        return any(e.reason.startswith("clipped") for e in self.events)


def guard_inputs(
    raw: dict[str, float | None], clip_ranges: dict[str, list[float]], flags: list[str]
) -> GuardResult:
    """Return the values the model may consume, and what was changed to get there.

    None or NaN passes through as None (missing). A flag is coerced to 1.0 when above 0.5, else 0.0,
    and logged when it was not already exactly 0 or 1. Any other value outside its clip range is
    replaced by the nearer bound and logged with the raw value: a unit error moves a linear score
    without bound, so it must not reach the model.
    """
    out: dict[str, float | None] = {}
    events: list[GuardEvent] = []
    for name, value in raw.items():
        if value is None or (isinstance(value, float) and math.isnan(value)):
            out[name] = None
            continue
        v = float(value)
        if name in flags:
            used = 1.0 if v > 0.5 else 0.0
            if used != v:
                events.append(GuardEvent(name, v, used, "coerced_flag"))
            out[name] = used
            continue
        lo, hi = clip_ranges.get(name, (-math.inf, math.inf))
        if v < lo:
            events.append(GuardEvent(name, v, lo, "clipped_low"))
            v = lo
        elif v > hi:
            events.append(GuardEvent(name, v, hi, "clipped_high"))
            v = hi
        out[name] = v
    return GuardResult(out, events)


def _sigmoid(z: float) -> float:
    if z >= 0:
        e = math.exp(-z)
        return 1.0 / (1.0 + e)
    e = math.exp(z)
    return e / (1.0 + e)


class StructuredLogistic:
    """Score one person from a dict of raw inputs, with the guard applied."""

    def __init__(self, contract: dict[str, Any], peer_baseline: dict[str, float] | None = None):
        if contract.get("contract_version") != CONTRACT_VERSION:
            raise ValueError(
                f"contract version {contract.get('contract_version')!r}, expected {CONTRACT_VERSION!r}"
            )
        self.c = contract
        self.features: list[str] = contract["feature_order"]
        self.flags: list[str] = contract["binary_flags"]
        self.design: list[str] = contract["design_columns"]
        self.mean = contract["scaler_mean"]
        self.scale = contract["scaler_scale"]
        self.coef = contract["coefficients"]
        self.intercept = contract["intercept"]
        self.a, self.b = contract["calibrator"]["a"], contract["calibrator"]["b"]
        self.fill = contract["fill_values"]
        self.clip = contract["clip_ranges"]
        self.peer = peer_baseline or contract["peer_baseline"]
        self.required: list[str] = contract.get("required_inputs", [])
        self.policy = contract["decision_policy"]

    @classmethod
    def from_file(
        cls, path: str | Path, peer_baseline: dict[str, float] | None = None
    ) -> StructuredLogistic:
        return cls(json.loads(Path(path).read_text(encoding="utf-8")), peer_baseline=peer_baseline)

    def design_row(self, values: dict[str, float | None]) -> tuple[dict[str, float], list[str]]:
        """Raw (guarded) inputs -> design columns; also returns the inputs that were filled."""
        filled = []
        x: dict[str, float] = {}
        for f in self.features:
            v = values.get(f)
            if v is None:
                v = self.fill[f]
                filled.append(f)
            x[f] = float(v)
        row = {}
        for col in self.design:
            if col == "age_sq_over_100":
                row[col] = x["age"] ** 2 / 100.0
            elif col == "log_systolic_bp":
                row[col] = math.log(max(x["systolic_bp"], 60.0))
            else:
                row[col] = x[col]
        return row, filled

    def contributions(self, row: dict[str, float]) -> list[tuple[str, float]]:
        """Per design column: coefficient x standardised value, its exact share of the logit."""
        return [
            (col, self.coef[col] * (row[col] - self.mean[col]) / self.scale[col])
            for col in self.design
        ]

    def logit(self, row: dict[str, float]) -> float:
        return self.intercept + sum(v for _, v in self.contributions(row))

    def expected_peer_risk(self, age: float, sex: float) -> float:
        p = self.peer
        return _sigmoid(
            p["intercept"]
            + p["age"] * age
            + p["age_sq_over_100"] * age * age / 100.0
            + p["sex_male"] * sex
        )

    def derive_inputs(
        self, raw: dict[str, float | None]
    ) -> tuple[dict[str, float | None], list[str]]:
        """A measured fasting glucose at or above 7.0 mmol/L counts as diabetes whether or not the person was told."""
        out = {f: raw.get(f) for f in self.features}
        derived = []
        fpg = raw.get("fasting_glucose")
        if (
            fpg is not None
            and not (isinstance(fpg, float) and math.isnan(fpg))
            and float(fpg) >= FPG_DIABETES_MMOL
            and not out.get("diabetes")
        ):
            out["diabetes"] = 1.0
            derived.append("diabetes<-fasting_glucose")
        return out, derived

    def decide(
        self,
        probability: float,
        relative_risk: float,
        guard_events: list,
        missing_required: list[str],
        prior_cvd: bool,
        threshold: float | None = None,
    ) -> tuple[str, list[str]]:
        """The contract's decision policy; returns the decision and the rules that fired."""
        thr = self.policy["refer_probability_threshold"] if threshold is None else threshold
        rr_refer, rr_recheck = (
            self.policy["refer_relative_risk"],
            self.policy["recheck_relative_risk"],
        )
        fired = []
        if prior_cvd:
            fired.append("prior_cvd")
        if probability >= thr:
            fired.append("probability>=threshold")
        if relative_risk >= rr_refer:
            fired.append("relative_risk>=refer")
        if fired:
            return "refer", fired
        if relative_risk >= rr_recheck:
            fired.append("relative_risk>=recheck")
        if any(e["reason"].startswith("clipped") for e in guard_events):
            fired.append("clipped_input")
        if missing_required:
            fired.append("missing_required_input")
        return ("recheck" if fired else "reassure"), fired

    def score(self, raw: dict[str, float | None], threshold: float | None = None) -> dict[str, Any]:
        inputs, derived = self.derive_inputs(raw)
        guarded = guard_inputs(inputs, self.clip, self.flags)
        row, filled = self.design_row(guarded.values)
        missing_required = [f for f in filled if f in self.required]
        parts = self.contributions(row)
        f = self.intercept + sum(v for _, v in parts)
        p = _sigmoid(
            -(self.a * f + self.b)
        )  # 1 / (1 + exp(a f + b)), as scikit-learn's Platt scaling
        peer = self.expected_peer_risk(row["age"], row["sex"])
        events = [e.__dict__ for e in guarded.events]
        decision, fired = self.decide(
            p, p / peer, events, missing_required, bool(raw.get("prior_cvd")), threshold=threshold
        )
        return {
            "logit": f,
            "probability": p,
            "relative_risk": p / peer,
            "peer_expected_probability": peer,
            "decision": decision,
            "decision_rules_fired": fired,
            "contributions": parts,
            "filled_inputs": filled,
            "missing_required": missing_required,
            "derived_inputs": derived,
            "guard_events": events,
            "model_id": self.c["model_id"],
            "version": self.c["version"],
        }
