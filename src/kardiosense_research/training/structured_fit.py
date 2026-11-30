"""Fit the structured office model on NHANES with Linked Mortality follow-up.

LABEL        CVD death within 10 years of the exam (`data.nhanes.label_at_horizon`); cycles whose
             censored share exceeds 10 % are dropped whole. Adults with prevalent CVD are
             excluded after labelling: the model is for primary prevention.
SPLIT        CRC32 hash on seqn: test 15 %, calibration 15 %, training the rest; stable on any
             machine and any run.
MODEL        StandardScaler then L2 LogisticRegression on the eight inputs plus age^2/100 and
             ln(max(SBP, 60)).
TUNING       Optuna TPE (seed 42, 20 trials) over C in [1e-3, 1e2] (log), maximising mean AUROC
             over 5-fold stratified CV inside the training split only.
CALIBRATION  Platt sigmoid on the calibration split. Isotonic is also fitted and reported; it
             would be kept only with a lower Brier score and at least 100 distinct outputs.
THRESHOLDS   On the calibration split: sensitivity 0.80 (used by the decision policy) and the
             precision-recall point nearest recall 0.70 (reported).
PEER         Logistic regression of the label on age, age^2/100 and sex over training plus
             calibration rows, for the relative risk.
"""

from __future__ import annotations

import numpy as np
import optuna
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from kardiosense_research.data.nhanes import INPUTS, hash_in_set, label_at_horizon

optuna.logging.set_verbosity(optuna.logging.WARNING)

MIN_CALIBRATOR_DISTINCT_OUTPUTS = 100
TARGET_RECALL = 0.70
RECOMMENDED_SENSITIVITY = 0.80
AGE_BANDS = ((30, 49), (50, 64), (65, 79))
DERIVED = ("age_sq_over_100", "log_systolic_bp")
# A person with no modifiable risk factor, for the young-smoker check.
HEALTHY_PEER = {
    "systolic_bp": 115.0,
    "diastolic_bp": 75.0,
    "bmi": 23.0,
    "smoking_current": 0.0,
    "smoking_ever": 0.0,
    "diabetes": 0.0,
}
YOUNG_SMOKER = {
    "age": 35.0,
    "sex": 1.0,
    "systolic_bp": 150.0,
    "diastolic_bp": 95.0,
    "bmi": 27.0,
    "smoking_current": 1.0,
    "smoking_ever": 1.0,
}


class LogisticDesign(BaseEstimator, TransformerMixin):
    """Input array in `features` order -> design matrix: the inputs plus age^2/100 and ln(max(SBP, 60)).

    `fill_` is the training nanmedian per input; a missing value is filled with it at transform time.
    """

    def __init__(self, features: list[str]):
        self.features = list(features)

    def fit(self, X, y=None):
        self.index_ = {f: i for i, f in enumerate(self.features)}
        self.design_columns_ = [f for f in INPUTS if f in self.index_] + list(DERIVED)
        arr = X.to_numpy(dtype=float) if hasattr(X, "to_numpy") else np.asarray(X, dtype=float)
        self.fill_ = np.nanmedian(arr, axis=0)
        return self

    def transform(self, X):
        arr = X.to_numpy(dtype=float) if hasattr(X, "to_numpy") else np.asarray(X, dtype=float)
        arr = np.where(np.isnan(arr), self.fill_, arr)
        sbp = np.clip(arr[:, self.index_["systolic_bp"]], 60.0, None)
        derived = {
            "age_sq_over_100": lambda: arr[:, self.index_["age"]] ** 2 / 100.0,
            "log_systolic_bp": lambda: np.log(sbp),
        }
        cols = [
            derived[c]() if c in derived else arr[:, self.index_[c]] for c in self.design_columns_
        ]
        return np.column_stack(cols)


def make_logistic(features: list[str], C: float) -> Pipeline:
    return Pipeline(
        [
            ("design", LogisticDesign(features)),
            ("scale", StandardScaler()),
            ("lr", LogisticRegression(C=C, max_iter=5000, class_weight=None)),
        ]
    )


def make_splits(
    seqn: np.ndarray, test_ratio: float = 0.15, cal_ratio: float = 0.15
) -> dict[str, np.ndarray]:
    test = hash_in_set(seqn, test_ratio)
    cal = hash_in_set(seqn, test_ratio + cal_ratio) & ~test
    return {"train": ~test & ~cal, "cal": cal, "test": test}


def tune_logistic(
    X: np.ndarray, y: np.ndarray, features: list[str], n_trials: int = 20, seed: int = 42
) -> optuna.Study:
    """Optuna over the regularisation strength C only, 5-fold stratified CV inside the training split."""
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y))

    def objective(trial: optuna.Trial) -> float:
        C = trial.suggest_float("C", 1e-3, 1e2, log=True)
        aucs = []
        for tr, va in folds:
            m = make_logistic(features, C).fit(X[tr], y[tr])
            aucs.append(roc_auc_score(y[va], m.predict_proba(X[va])[:, 1]))
        return float(np.mean(aucs))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study


def calibration_stats(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> dict:
    bins = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return {
        "brier": float(brier_score_loss(y, p)),
        "ece": float(ece),
        "n_distinct": int(len(np.unique(np.round(p, 4)))),
    }


def choose_calibrator(
    fitted, X_cal: np.ndarray, y_cal: np.ndarray
) -> tuple[CalibratedClassifierCV, dict]:
    candidates = {}
    for method in ("sigmoid", "isotonic"):
        cal = CalibratedClassifierCV(fitted, cv="prefit", method=method)
        cal.fit(X_cal, y_cal)
        candidates[method] = (cal, calibration_stats(y_cal, cal.predict_proba(X_cal)[:, 1]))
    sig, iso = candidates["sigmoid"][1], candidates["isotonic"][1]
    chosen = (
        "isotonic"
        if (iso["brier"] < sig["brier"] and iso["n_distinct"] >= MIN_CALIBRATOR_DISTINCT_OUTPUTS)
        else "sigmoid"
    )
    return candidates[chosen][0], {
        "chosen": chosen,
        "sigmoid": sig,
        "isotonic": iso,
        "min_distinct_outputs": MIN_CALIBRATOR_DISTINCT_OUTPUTS,
    }


def threshold_for_recall(y: np.ndarray, p: np.ndarray, target: float = TARGET_RECALL) -> float:
    precisions, recalls, thresholds = precision_recall_curve(y, p)
    idx = int(np.argmin(np.abs(recalls[:-1] - target)))
    return float(thresholds[min(idx, len(thresholds) - 1)])


def _confusion(y: np.ndarray, pred: np.ndarray) -> dict:
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum())
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    ppv = tp / max(tp + fp, 1)
    npv = tn / max(tn + fn, 1)
    return {
        "flagged_pct": float(100 * pred.mean()),
        "sensitivity": sens,
        "specificity": spec,
        "ppv": ppv,
        "npv": npv,
        "caught": tp,
        "missed": fn,
        "false_alarms": fp,
    }


def operating_characteristics(y_cal, p_cal, y_test, p_test, age_test, recall_threshold) -> dict:
    """Thresholds chosen on the calibration split for a ladder of sensitivities, applied to test."""
    ladder = []
    for target in (0.60, 0.70, 0.80, 0.90, 0.95):
        thr = float(np.percentile(p_cal[y_cal == 1], 100 * (1 - target)))
        ladder.append(
            {
                "target_sensitivity_on_cal": target,
                "threshold": thr,
                **_confusion(y_test, p_test >= thr),
            }
        )
    recommended = next(
        r for r in ladder if r["target_sensitivity_on_cal"] == RECOMMENDED_SENSITIVITY
    )
    bands = {}
    for lo, hi in AGE_BANDS:
        m = (age_test >= lo) & (age_test <= hi)
        if y_test[m].sum() >= 5:
            bands[f"{lo}-{hi}"] = {
                "n": int(m.sum()),
                "events": int(y_test[m].sum()),
                "model_auroc": float(roc_auc_score(y_test[m], p_test[m])),
                "age_only_auroc": float(roc_auc_score(y_test[m], age_test[m])),
            }
    return {
        "recall_0.70_point": {
            "threshold": recall_threshold,
            **_confusion(y_test, p_test >= recall_threshold),
        },
        "recommended": {
            "rule": f"sensitivity {RECOMMENDED_SENSITIVITY} on the calibration split",
            **recommended,
        },
        "sensitivity_ladder": ladder,
        "auroc_model": float(roc_auc_score(y_test, p_test)),
        "auroc_age_only": float(roc_auc_score(y_test, age_test)),
        "auroc_by_age_band": bands,
    }


def fit_peer_baseline(age: np.ndarray, sex: np.ndarray, y: np.ndarray) -> dict:
    """label ~ age + age^2/100 + sex (logistic, effectively unpenalised)."""
    X = np.column_stack([age, age**2 / 100.0, sex])
    lr = LogisticRegression(max_iter=5000, C=1e6).fit(X, y)
    return {
        "intercept": float(lr.intercept_[0]),
        "age": float(lr.coef_[0][0]),
        "age_sq_over_100": float(lr.coef_[0][1]),
        "sex_male": float(lr.coef_[0][2]),
    }


def _fill_with_train_medians(frame: pd.DataFrame, train_mask: np.ndarray, features: list[str]):
    out, medians = frame.copy(), {}
    for col in features:
        if out[col].isna().any():
            medians[col] = float(out.loc[train_mask, col].median())
            out[col] = out[col].fillna(medians[col])
    return out, medians


def fit(
    cohort: pd.DataFrame,
    horizon_years: float = 10.0,
    n_trials: int = 20,
    seed: int = 42,
    C: float | None = None,
    features: list[str] | None = None,
) -> dict:
    """Label, split, tune (or use the given C), fit, calibrate, set thresholds and evaluate.

    Returns the fitted calibrated model, the training-split frame (for the clip ranges) and a report.
    """
    features = list(features or INPUTS)
    labelled, label_report = label_at_horizon(cohort, horizon_years, "cvd_death")
    prevalent = labelled["prevalent_cvd"] == 1
    label_report["prevalent_cvd_excluded"] = {
        "rows": int(prevalent.sum()),
        "events": int(labelled.loc[prevalent, "label"].sum()),
    }
    labelled = labelled[~prevalent]
    label_report["n_training_frame"], label_report["n_training_events"] = (
        int(len(labelled)),
        int(labelled["label"].sum()),
    )
    splits = make_splits(labelled["seqn"].to_numpy())
    filled, medians = _fill_with_train_medians(labelled, splits["train"], features)
    X = filled[features].to_numpy(dtype=np.float32)
    y = filled["label"].to_numpy(dtype=int)
    tr, ca, te = splits["train"], splits["cal"], splits["test"]

    study = None
    if C is None:
        study = tune_logistic(X[tr], y[tr], features, n_trials=n_trials, seed=seed)
        C = float(study.best_params["C"])
    fitted = make_logistic(features, C).fit(X[tr], y[tr])
    calibrated, cal_report = choose_calibrator(fitted, X[ca], y[ca])
    p_cal = calibrated.predict_proba(X[ca])[:, 1]
    recall_threshold = threshold_for_recall(y[ca], p_cal)
    p_test = calibrated.predict_proba(X[te])[:, 1]
    age = filled["age"].to_numpy(dtype=float)
    operating = operating_characteristics(y[ca], p_cal, y[te], p_test, age[te], recall_threshold)

    per_cycle = {}
    for cyc, idx in filled[te].groupby("cycle").indices.items():
        if y[te][idx].sum() >= 10:
            per_cycle[cyc] = {
                "n": int(len(idx)),
                "events": int(y[te][idx].sum()),
                "auroc": float(roc_auc_score(y[te][idx], p_test[idx])),
            }
    temporal = {}
    for cyc in label_report["cycles_excluded_short_followup"]:
        sub = cohort[cohort["cycle"] == cyc]
        for h in (8, 5, 3):
            lab, rep = label_at_horizon(sub, h, "cvd_death")
            if rep["n_events"] >= 20 and not rep["cycles_excluded_short_followup"]:
                lab_f = lab.copy()
                for col in features:
                    lab_f[col] = lab_f[col].fillna(
                        medians.get(col, float(filled.loc[tr, col].median()))
                    )
                pp = calibrated.predict_proba(lab_f[features].to_numpy(dtype=np.float32))[:, 1]
                temporal[cyc] = {
                    "horizon_years": h,
                    "n": rep["n_labelled"],
                    "events": rep["n_events"],
                    "auroc": float(roc_auc_score(lab["label"], pp)),
                    "note": "shorter horizon than training; discrimination only",
                }
                break

    dev = tr | ca
    peer = fit_peer_baseline(age[dev], filled["sex"].to_numpy(dtype=float)[dev], y[dev])
    young = pd.DataFrame([{**dict.fromkeys(features, 0.0), **YOUNG_SMOKER}])[features]  # diabetes 0
    healthy = young.copy()
    for k, v in HEALTHY_PEER.items():
        healthy[k] = v
    p_young = float(calibrated.predict_proba(young.to_numpy(dtype=float))[:, 1][0])
    p_healthy = float(calibrated.predict_proba(healthy.to_numpy(dtype=float))[:, 1][0])

    design, lr = fitted.named_steps["design"], fitted.named_steps["lr"]
    report = {
        "label": label_report,
        "feature_names": features,
        "split": {
            "method": "crc32 hash on seqn, test 0.15, calibration 0.15",
            **{k: int(v.sum()) for k, v in splits.items()},
            "event_rate": {k: float(y[v].mean()) for k, v in splits.items()},
        },
        "C": C,
        "optuna": (
            {
                "n_trials": len(study.trials),
                "best_cv_auroc": float(study.best_value),
                "seed": seed,
                "objective": "mean AUROC over 5-fold StratifiedKFold within the training split",
            }
            if study is not None
            else {"skipped": "C was given"}
        ),
        "calibration": cal_report,
        "test": {
            "auroc": float(roc_auc_score(y[te], p_test)),
            **calibration_stats(y[te], p_test),
            "per_cycle": per_cycle,
        },
        "operating_points": operating,
        "peer_baseline": peer,
        "young_smoker_check": {
            "profile": "35-year-old man, current smoker, BP 150/95, BMI 27",
            "risk": p_young,
            "healthy_same_age_sex_peer_risk": p_healthy,
            "relative_risk_vs_healthy_peer": p_young / max(p_healthy, 1e-9),
        },
        "temporal_check_excluded_cycles": temporal,
        "standardised_coefficients": dict(
            zip(design.design_columns_, lr.coef_[0].round(5).tolist(), strict=True)
        ),
    }
    return {"calibrated": calibrated, "train_frame": filled[tr], "report": report}
