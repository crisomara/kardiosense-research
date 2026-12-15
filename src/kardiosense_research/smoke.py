"""End-to-end run on synthetic data, on CPU, with no download: every step of the pipeline once.

Writes small synthetic caches, checks the label masks, trains two seeds for one epoch, scores
validation and two held-out sources under every lead configuration, applies the lead-set rule,
scores a WFDB record and a CSV record, refuses a flat record, fits the structured model on a
synthetic cohort and scores the golden inputs with the contract it wrote.

Only the sizes are reduced (records, epochs, batch size, bootstrap resamples, Optuna trials,
min_positives); the code path is the one a full run takes. The numbers it prints mean nothing
about real performance.
"""

from __future__ import annotations

import copy
import json
import tempfile
import time
from pathlib import Path

import numpy as np

from kardiosense_research import config as cfg
from kardiosense_research.constants import MASKED_CLASS, RETURNED_CLASSES
from kardiosense_research.data import synthetic
from kardiosense_research.evaluation.heldout import evaluate_runs, interval_summary
from kardiosense_research.evaluation.lead_choice import choose_leads, print_paired
from kardiosense_research.inference.ecg import ECGPredictor, UnusableRecordError
from kardiosense_research.inference.readers import RawRecord, read_record
from kardiosense_research.inference.structured import score_file
from kardiosense_research.training import structured_contract, structured_fit
from kardiosense_research.training.checks import label_mask_check
from kardiosense_research.training.train import (
    prepare,
    train_seeds,
    write_manifest,
)

SMOKE_OVERRIDES = {
    "train_sources": synthetic.SMOKE_TRAIN,
    "heldout_sources": synthetic.SMOKE_HELDOUT,
    "seeds": [42, 43],
    "epochs": 1,
    "batch_size": 16,
    "eval_batch_size": 32,
    "train_eval_records": 32,
    "min_positives": 10,
    "num_workers": 0,
}


def smoke_configs() -> tuple[dict, dict]:
    run_config = {**cfg.load_run_config(), **copy.deepcopy(SMOKE_OVERRIDES)}
    lead_config = copy.deepcopy(cfg.load_lead_config())
    lead_config["decision_rule"].update({"min_positives": 10, "bootstrap_resamples": 50})
    return run_config, lead_config


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"smoke check failed: {message}")


def run_ecg(work: Path) -> dict:
    caches, ckpts, results = work / "caches", work / "checkpoints", work / "results"
    synthetic.write_synthetic_caches(caches)
    run_config, lead_config = smoke_configs()
    plan = prepare(caches, run_config, lead_config)
    for line in label_mask_check(plan):
        print(line)
    print(
        f"{len(plan.train_idx)} train / {len(plan.val_idx)} validation records; pos_weight "
        f"{[round(float(v), 3) for v in plan.pos_weight]}"
    )
    runs = train_seeds(plan, ckpts, results, device="cpu", num_workers=0)
    write_manifest(plan, runs, results, "cpu")
    labels = list(runs)
    _check(all((ckpts / f"{lab}.pt").exists() for lab in labels), "a best checkpoint is missing")
    written = evaluate_runs(plan, ckpts, results, caches, "cpu", labels, num_workers=0)
    interval_summary(
        results,
        labels,
        ["validation"] + written["heldout_sources"],
        n_boot=20,
        min_positives=run_config["min_positives"],
    )
    decision = choose_leads(results, lead_config)
    print_paired(decision)
    _check(
        len(decision["verdicts"]) == len(lead_config["configurations"]),
        "lead rule did not score every set",
    )

    predictor = ECGPredictor([ckpts / f"{labels[0]}.pt"])
    wfdb_path = synthetic.write_wfdb_record(work / "records", "afib_example", {"AFIB": 1}, seed=5)
    csv_path = synthetic.write_csv_record(
        work / "records" / "three_leads.csv", {"NORM": 1}, seed=6, lead_names=("I", "II", "V2")
    )
    outputs = [
        predictor.predict(read_record(wfdb_path)),
        predictor.predict(read_record(csv_path, fs=500)),
    ]
    for out in outputs:
        _check(
            tuple(out["probabilities"]) == RETURNED_CLASSES
            and MASKED_CLASS not in out["probabilities"],
            "predict returned the wrong classes",
        )
    _check(outputs[1]["leads_used"] == ["I", "II", "V2"], "CSV leads were not mapped by name")
    flat = RawRecord(
        signal=np.zeros((5000, 2), dtype=np.float32), lead_names=["I", "II"], fs=500, source="flat"
    )
    try:
        predictor.predict(flat)
        raise SystemExit("smoke check failed: a flat record was scored")
    except UnusableRecordError:
        pass
    return {
        "runs": runs,
        "recommended": (decision["recommended"] or {}).get("configuration"),
        "predict_example": outputs[0],
    }


def run_structured(work: Path) -> dict:
    cohort = synthetic.synthetic_cohort(6000, seed=0)
    result = structured_fit.fit(cohort, n_trials=3)
    contract_path, manifest_path = structured_contract.write_outputs(result, work / "structured")
    people = [{"id": name, **inputs} for name, inputs in structured_contract.GOLDEN_INPUTS.items()]
    input_path = work / "structured" / "people.json"
    input_path.write_text(json.dumps(people), encoding="utf-8")
    scored = score_file(contract_path, input_path)
    decisions = {s["id"]: s["decision"] for s in scored}
    _check(decisions["prior_cvd_48M"] == "refer", "prior CVD did not refer")
    _check(
        "missing_required_input" in scored[4]["decision_rules_fired"]
        or decisions["missing_diabetes_40F"] == "refer",
        "a missing required input did not force at least recheck",
    )
    return {
        "test_auroc": result["report"]["test"]["auroc"],
        "C": result["report"]["C"],
        "decisions": decisions,
    }


def run(workdir: str | Path | None = None) -> dict:
    started = time.time()
    with tempfile.TemporaryDirectory(
        prefix="kardiosense_smoke_", ignore_cleanup_errors=True
    ) as tmp:
        work = Path(workdir) if workdir else Path(tmp)
        work.mkdir(parents=True, exist_ok=True)
        summary = {"ecg": run_ecg(work), "structured": run_structured(work)}
        summary["seconds"] = round(time.time() - started, 1)
        summary["ecg"].pop("predict_example")
        print(json.dumps(summary, indent=1, default=str))
        print(
            "smoke run passed (synthetic data: the numbers above say nothing about real performance)"
        )
        return summary
