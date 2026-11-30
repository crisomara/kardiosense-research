import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from kardiosense_research import config as cfg
from kardiosense_research.constants import CLASS_LABELS
from kardiosense_research.evaluation.lead_choice import (
    auroc_columns,
    choose_leads,
    load_paired_scores,
    paired_choose,
)


def test_rank_auroc_matches_sklearn():
    rng = np.random.default_rng(0)
    y = rng.random(200) < 0.3
    scores = rng.random((200, 3)) + y[:, None] * np.array([0.0, 0.3, 1.0])
    expected = [roc_auc_score(y, scores[:, k]) for k in range(3)]
    assert auroc_columns(y, scores) == pytest.approx(expected)
    assert np.isnan(auroc_columns(np.zeros(5, bool), scores[:5])).all()


def _write_scores(results, label, source, config_names, noise_seed, degrade):
    """Records where every class is known (the same records for every label of a source);
    `degrade` maps a configuration to the extra score noise it gets."""
    n = 400
    truths = (np.random.default_rng(len(source)).random((n, len(CLASS_LABELS))) < 0.3).astype(
        np.float32
    )
    known = np.ones_like(truths)
    rng = np.random.default_rng(noise_seed)
    base = truths + rng.normal(0, 0.4, truths.shape)
    scores = np.stack(
        [base + rng.normal(0, degrade.get(name, 0.0), truths.shape) for name in config_names]
    )
    np.savez(
        results / f"scores_{label}_{source}.npz",
        config_names=np.array(config_names),
        scores=(1 / (1 + np.exp(-scores))).astype(np.float16),
        truths=truths,
        known=known,
        class_labels=np.array(CLASS_LABELS),
    )


def test_rule_fails_a_degraded_set_and_prefers_fewest_regions(tmp_path):
    lead_config = cfg.load_lead_config()
    names = list(lead_config["configurations"])
    degrade = {"R0_rhythm": 3.0, "1_II": 3.0}
    for seed, label in ((1, "run_seed42"), (2, "run_seed43")):
        for source in ("georgia", "sph"):
            _write_scores(tmp_path, label, source, names, [seed, len(source)], degrade)
    np.savez(tmp_path / "scores_georgia.npz", config_names=np.array(["x"]))  # no label: ignored
    paired = load_paired_scores(tmp_path, ["georgia", "sph"])
    assert paired["georgia"]["labels"] == ["run_seed42", "run_seed43"]
    result = choose_leads(tmp_path, lead_config, n_boot=100)
    verdicts = {v["configuration"]: v for v in result["verdicts"]}
    assert not verdicts["R0_rhythm"]["passes"] and verdicts["R0_rhythm"]["failures"]
    assert result["tested_on"] == {
        "AFIB": "georgia",
        "HYP": "georgia",
        "CD": "georgia",
        "MI": "georgia",
    }
    recommended = result["recommended"]
    assert recommended is not None and recommended["shippable"]
    passing = [v for v in result["verdicts"] if v["passes"] and v["shippable"]]
    assert recommended["n_regions"] == min(v["n_regions"] for v in passing)


def test_a_class_no_source_can_test_is_undecided(tmp_path):
    lead_config = cfg.load_lead_config()
    names = list(lead_config["configurations"])
    _write_scores(tmp_path, "s42", "georgia", names, 0, {})
    paired = load_paired_scores(tmp_path, ["georgia"])
    rule = {**lead_config["decision_rule"], "min_positives": 10_000}
    result = paired_choose(paired, ["georgia"], rule, lead_config["configurations"], n_boot=10)
    assert result["recommended"] is None
    assert result["undecided_classes"] == ["AFIB", "CD", "HYP", "MI"]
