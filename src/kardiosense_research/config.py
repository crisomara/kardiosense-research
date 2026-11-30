"""Load the checked-in run-4 configuration files.

`configs/run4.json` holds the training recipe, `configs/lead_configurations_run4.json` the candidate
lead sets and the lead-set rule, `configs/frozen_backbone_run4.json` the SHA-256 and settings of the
three frozen run-4 checkpoints. Each loader takes an optional path so a user can point at an edited
copy; by default the files shipped inside the package are read.
"""

from __future__ import annotations

import json
from importlib import resources
from pathlib import Path
from typing import Any

from kardiosense_research.constants import LEAD_NAMES

RUN_CONFIG = "run4.json"
LEAD_CONFIG = "lead_configurations_run4.json"
FROZEN_RECORD = "frozen_backbone_run4.json"


def _read(name: str, path: str | Path | None) -> dict[str, Any]:
    if path is not None:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    text = (
        resources.files("kardiosense_research")
        .joinpath("configs", name)
        .read_text(encoding="utf-8")
    )
    return json.loads(text)


def load_run_config(path: str | Path | None = None) -> dict[str, Any]:
    return _read(RUN_CONFIG, path)


def load_lead_config(path: str | Path | None = None) -> dict[str, Any]:
    """The lead configuration file; every lead name in it is checked against `LEAD_NAMES`."""
    config = _read(LEAD_CONFIG, path)
    for name, entry in config["configurations"].items():
        unknown = [lead for lead in entry["leads"] if lead not in LEAD_NAMES]
        if unknown:
            raise ValueError(f"{name}: unknown lead names {unknown}")
    return config


def load_frozen_record(path: str | Path | None = None) -> dict[str, Any]:
    return _read(FROZEN_RECORD, path)


def lead_configurations(lead_config: dict[str, Any]) -> dict[str, tuple[str, ...]]:
    return {name: tuple(entry["leads"]) for name, entry in lead_config["configurations"].items()}


def configuration_weights(lead_config: dict[str, Any]) -> dict[str, float]:
    return {
        name: float(entry.get("weight", 0.0))
        for name, entry in lead_config["configurations"].items()
        if float(entry.get("weight", 0.0)) > 0
    }


def shippable_configurations(lead_config: dict[str, Any]) -> tuple[str, ...]:
    return tuple(
        name
        for name, entry in lead_config["configurations"].items()
        if entry.get("shippable", False)
    )


def recipe(
    run_config: dict[str, Any], lead_config: dict[str, Any], train_sources: list[str] | None = None
) -> dict:
    """The recipe dict written into every checkpoint, in the form the frozen record stores it.

    A finished or partial run is reused only when its recorded recipe equals this one.
    """
    sources = train_sources if train_sources is not None else run_config["train_sources"]
    return {
        "edge_fix": bool(run_config["edge_fix"]),
        "edge_blank_p": float(run_config["edge_blank_p"]),
        "edge_blank_max_s": float(run_config["edge_blank_max_s"]),
        "flat_lead_mask": bool(run_config["flat_lead_mask"]),
        "code15_norm_rule": run_config["code15_norm_rule"],
        "code15_norm_weight": float(run_config["code15_norm_weight"]),
        "cardiomyopathy_rule": run_config["cardiomyopathy_rule"],
        "scale_channel": bool(run_config["scale_channel"]),
        "random_subset_share": float(run_config["random_subset_share"]),
        "pos_weight_power": float(run_config["pos_weight_power"]),
        "max_pos_weight": float(run_config["max_pos_weight"]),
        "configuration_weights": configuration_weights(lead_config),
        "train_sources": sorted(sources),
        "epochs": int(run_config["epochs"]),
        "lr": float(run_config["lr"]),
    }
