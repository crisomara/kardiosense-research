import json

import numpy as np
import pandas as pd
import pytest
import torch

from kardiosense_research import config as cfg
from kardiosense_research.constants import CLASS_LABELS
from kardiosense_research.evaluation.heldout import evaluate_runs, interval_summary
from kardiosense_research.training import checkpoints as ck
from kardiosense_research.training.checks import deterministic_checks, label_mask_check
from kardiosense_research.training.train import (
    prepare,
    train_seeds,
)


@pytest.fixture(scope="module")
def trained(tiny_caches, tmp_path_factory):
    import copy

    run_config = copy.deepcopy(cfg.load_run_config())
    run_config.update(
        {
            "train_sources": ["ptbxl", "code15_s1", "code15_s2", "cinc2017", "samitrop"],
            "heldout_sources": ["georgia"],
            "seeds": [42],
            "epochs": 1,
            "batch_size": 8,
            "eval_batch_size": 16,
            "train_eval_records": 8,
            "min_positives": 2,
            "num_workers": 0,
        }
    )
    plan = prepare(tiny_caches, run_config, cfg.load_lead_config())
    work = tmp_path_factory.mktemp("train")
    runs = train_seeds(plan, work / "ckpt", work / "results", "cpu", num_workers=0)
    return plan, runs, work


def test_plan_masks_and_weights(trained):
    plan, _, _ = trained
    assert (
        plan.train_sources == ["ptbxl", "code15_s1", "code15_s2", "cinc2017", "samitrop"]
        and not plan.missing
    )
    assert (
        plan.pos_weight.shape == (7,)
        and float(plan.pos_weight[CLASS_LABELS.index("CARDIOMYOPATHY")]) == 1.0
    )
    lines = label_mask_check(plan)
    assert any("cinc2017" in line and "MI" in line for line in lines)
    assert plan.recipe["train_sources"] == sorted(plan.train_sources)


def test_checkpoint_contents_and_strict_reload(trained):
    plan, runs, work = trained
    path = work / "ckpt" / "v31_backbone_r4_seed42.pt"
    blob = torch.load(path, map_location="cpu", weights_only=True)
    assert {
        "state_dict",
        "config",
        "label",
        "epoch",
        "val_macro_auroc",
        "val_select_auprc",
        "select_exclude",
        "label_crosswalk_version",
        "history",
        "recipe",
    } <= set(blob)
    assert (
        blob["select_exclude"] == ["CARDIOMYOPATHY"] and blob["label_crosswalk_version"] == "v3.1"
    )
    assert blob["recipe"] == json.loads(json.dumps(plan.recipe))
    ck.load_checkpoint(path)
    history = json.loads((work / "results" / "history_v31_backbone_r4_seed42.json").read_text())
    assert history[0]["epoch"] == 1 and history[0]["epoch_records"] > 0
    assert ck.complete_marker(work / "ckpt", "v31_backbone_r4_seed42").exists()


def test_finished_seed_is_skipped_only_with_the_same_recipe(trained):
    plan, _, work = trained
    again = train_seeds(plan, work / "ckpt", work / "results", "cpu", num_workers=0)
    assert again["v31_backbone_r4_seed42"]["resumed"] is True
    assert (
        ck.resolve_checkpoint(work / "ckpt", "v31_backbone_r4_seed42", {**plan.recipe, "lr": 1.0})
        is None
    )


def test_deterministic_checks_report_differences(trained, tiny_caches):
    plan, _, _ = trained
    checks = deterministic_checks(plan, tiny_caches)
    assert checks["n_train"]["got"] == len(plan.train_idx) and not checks["n_train"]["ok"]
    assert checks["cache_records.ptbxl"] == {"expected": 17520, "got": 24, "ok": False}


def test_heldout_scoring_writes_every_lead_set(trained, tiny_caches):
    plan, runs, work = trained
    results = work / "results"
    written = evaluate_runs(
        plan, work / "ckpt", results, tiny_caches, "cpu", list(runs), num_workers=0
    )
    assert written["heldout_sources"] == ["georgia"]
    table = pd.read_csv(results / "lead_configuration_table.csv")
    assert sorted(table["configuration"]) == sorted(cfg.load_lead_config()["configurations"])
    with np.load(results / "scores_v31_backbone_r4_seed42_georgia.npz") as z:
        assert z["scores"].shape == (11, 24, 7) and list(z["class_labels"]) == list(CLASS_LABELS)
    summary = interval_summary(
        results, list(runs), ["validation", "georgia"], n_boot=5, min_positives=2
    )
    assert "CARDIOMYOPATHY" not in set(summary["class"])  # masked everywhere, so never scored
