import pytest
import torch

from kardiosense_research.constants import CLASS_LABELS, N_CLASSES, N_LEADS, N_SAMPLES
from kardiosense_research.models.ecg import KardioSenseECGModelV31, count_parameters
from kardiosense_research.training.loss import (
    masked_bce_with_logits,
    masked_loss_parts,
    positive_weights,
    unknown_flip_invariant,
)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return KardioSenseECGModelV31().eval()


def test_shapes_and_size_match_run4(model):
    sig, mask = torch.randn(2, N_LEADS, N_SAMPLES), torch.ones(2, N_LEADS)
    with torch.no_grad():
        logits, attention = model(sig, mask)
        embedding = model.get_ecg_embedding(sig, mask)
    assert logits.shape == (2, N_CLASSES)
    assert attention.shape == (2, 79)
    assert embedding.shape == (2, 256)
    assert count_parameters(model) == 2_241_512
    assert len(model.state_dict()) == 92


def test_config_round_trip(model):
    config = model.config()
    assert config == {
        "architecture": "KardioSenseECGModelV31",
        "n_leads": 12,
        "n_classes": 7,
        "label_names": list(CLASS_LABELS),
        "n_sources": 0,
        "scale_channel": False,
    }
    rebuilt = KardioSenseECGModelV31.from_config(config)
    rebuilt.load_state_dict(model.state_dict(), strict=True)


@pytest.mark.parametrize(
    "change", [{"scale_channel": True}, {"n_sources": 12}, {"architecture": "Other"}]
)
def test_from_config_refuses_what_it_cannot_build(model, change):
    with pytest.raises(ValueError):
        KardioSenseECGModelV31.from_config({**model.config(), **change})


def test_masked_loss_ignores_unknown_entries():
    torch.manual_seed(1)
    logits = torch.randn(6, N_CLASSES)
    targets = (torch.rand(6, N_CLASSES) > 0.5).float()
    known = torch.zeros(6, N_CLASSES)
    known[:, [0, 2, 4]] = 1.0
    pos_weight = torch.full((N_CLASSES,), 3.0)
    assert unknown_flip_invariant(logits, targets, known, pos_weight)
    manual = masked_loss_parts(logits, targets, known, pos_weight).sum() / known.sum()
    assert torch.allclose(masked_bce_with_logits(logits, targets, known, pos_weight), manual)


def test_masked_loss_with_nothing_known_is_zero_with_a_gradient():
    logits = torch.randn(3, N_CLASSES, requires_grad=True)
    loss = masked_bce_with_logits(logits, torch.ones(3, N_CLASSES), torch.zeros(3, N_CLASSES))
    loss.backward()
    assert float(loss) == 0.0 and logits.grad is not None


def test_positive_weights_count_known_entries_only_and_cap():
    targets = torch.tensor([[1.0, 0.0, 1.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    known = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    weights = positive_weights(targets, known, max_weight=20.0)
    assert weights.tolist() == pytest.approx([3.0, 2.0, 1.0])  # class 3 has no known positive: 1.0
    many_negatives = positive_weights(
        torch.tensor([[1.0]] + [[0.0]] * 50), torch.ones(51, 1), max_weight=20.0
    )
    assert float(many_negatives[0]) == 20.0
