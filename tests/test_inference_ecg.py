import json

import numpy as np
import pytest
import torch

from kardiosense_research.cli import main
from kardiosense_research.constants import MASKED_CLASS, RETURNED_CLASSES
from kardiosense_research.data import synthetic
from kardiosense_research.inference.ecg import ECGPredictor, UnusableRecordError, model_input
from kardiosense_research.inference.readers import RawRecord, read_record
from kardiosense_research.models.ecg import KardioSenseECGModelV31
from kardiosense_research.training.checkpoints import save_checkpoint


@pytest.fixture(scope="module")
def weights(tmp_path_factory):
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("weights") / "untrained.pt"
    save_checkpoint(
        KardioSenseECGModelV31().eval(),
        path,
        "untrained",
        0,
        None,
        recipe={},
        select_exclude=["CARDIOMYOPATHY"],
    )
    return path


def _record(names, signal=None, fs=500):
    if signal is None:
        signal = synthetic.synthetic_ecg({"NORM": 1}, np.random.default_rng(0), fs=fs)[
            :, : len(names)
        ]
    return RawRecord(np.asarray(signal, np.float32), list(names), fs, "test")


def test_model_input_drops_flat_and_zeroes_constant_leads():
    raw = synthetic.synthetic_ecg({"NORM": 1}, np.random.default_rng(1))[:, :4].copy()
    raw[:, 2] = 0.0  # exactly flat: dropped before preprocessing
    raw[:, 3] = 1.5  # stuck at a value: ptp 0 too, so dropped as well
    raw[:100, 1] = np.nan  # a non-finite sample: dropped
    sig, mask, notes = model_input(_record(["I", "AVR", "V2", "V3"], raw))
    assert mask.tolist() == [1.0] + [0.0] * 11
    assert notes["leads_dropped_flat_or_non_finite"] == ["aVR", "V2", "V3"]
    assert sig.shape == (12, 5000) and (sig[1:] == 0).all()


def test_model_input_zeroes_a_nearly_constant_raw_lead():
    raw = synthetic.synthetic_ecg({"NORM": 1}, np.random.default_rng(2))[:, :2].copy()
    t = np.arange(len(raw)) / 500
    raw[:, 1] = 1000.0 + 1e-4 * np.sin(2 * np.pi * t)  # moves, but by less than 1e-6 x its level
    sig, mask, notes = model_input(_record(["I", "II"], raw))
    assert notes["leads_constant_zeroed"] == ["II"] and mask[1] == 0.0 and (sig[1] == 0).all()


def test_all_flat_or_unknown_leads_are_refused():
    with pytest.raises(UnusableRecordError):
        model_input(_record(["I", "II"], np.zeros((5000, 2))))
    with pytest.raises(UnusableRecordError):
        model_input(_record(["X1", "X2"]))


def test_predict_never_returns_cardiomyopathy(weights, tmp_path):
    predictor = ECGPredictor([weights])
    out = predictor.predict(
        read_record(synthetic.write_wfdb_record(tmp_path, "rec", seed=3)), with_embedding=True
    )
    assert (
        tuple(out["probabilities"]) == RETURNED_CLASSES
        and MASKED_CLASS not in out["predicted_labels"]
    )
    assert out["leads_used"] == list(synthetic.LEAD_NAMES) and len(out["embedding"]) == 256
    assert out["checkpoints"][0]["frozen_run4_seed"] is None and "not a diagnosis" in out["WARNING"]
    with pytest.raises(ValueError, match="frozen"):
        ECGPredictor([weights], require_frozen=True)


def test_csv_and_npy_readers_map_leads_by_name(weights, tmp_path):
    csv_path = synthetic.write_csv_record(tmp_path / "r.csv", seed=4, lead_names=("V2", "I", "II"))
    out = ECGPredictor([weights]).predict(read_record(csv_path, fs=500))
    assert out["leads_used"] == ["I", "II", "V2"]
    with pytest.raises(ValueError):
        read_record(csv_path)  # CSV needs --fs
    npy = tmp_path / "r.npy"
    np.save(npy, synthetic.synthetic_ecg({"NORM": 1}, np.random.default_rng(5))[:, :2])
    assert read_record(npy, fs=500, leads=["I", "II"]).signal.shape == (5000, 2)


def test_cli_predict_writes_json_and_refuses_flat(weights, tmp_path, capsys):
    rec = synthetic.write_wfdb_record(tmp_path, "cli_rec", seed=6)
    assert (
        main(["predict", str(rec), "--weights", str(weights), "--out", str(tmp_path / "o.json")])
        == 0
    )
    assert json.loads((tmp_path / "o.json").read_text())["threshold"] == 0.5
    flat = tmp_path / "flat.csv"
    flat.write_text("I,II\n" + "0,0\n" * 5000)
    assert main(["predict", str(flat), "--fs", "500", "--weights", str(weights)]) == 2
    assert "refused" in capsys.readouterr().out
