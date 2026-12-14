"""Packaging guards: pins, the Kubernetes recipe copies and the Job arguments stay in step."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from kardiosense_research.cli import build_parser

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "src" / "kardiosense_research" / "configs"


def _pins(lines) -> dict[str, str]:
    out = {}
    for line in lines:
        line = line.split("#", 1)[0].strip()
        if line:
            name, version = line.split("==")
            out[name.strip().lower()] = version.strip()
    return out


def test_requirements_txt_repeats_the_pyproject_pins():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    from_pyproject = _pins(project["dependencies"])
    from_requirements = _pins((ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines())
    assert from_pyproject == from_requirements
    assert from_pyproject["torch"] == "2.3.0"
    assert project["scripts"]["kardiosense"] == "kardiosense_research.cli:main"


@pytest.mark.parametrize("name", ["run4.json", "lead_configurations_run4.json"])
def test_kubernetes_recipe_is_the_packaged_recipe(name):
    assert (ROOT / "k8s" / "base" / name).read_bytes() == (CONFIGS / name).read_bytes()


@pytest.mark.parametrize(
    "path",
    ["k8s/base/job.yaml", "k8s/overlays/smoke/job-smoke.yaml", "k8s/overlays/gpu/job-gpu.yaml"],
)
def test_job_arguments_parse(path):
    yaml = pytest.importorskip("yaml")
    job = yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))
    args = job["spec"]["template"]["spec"]["containers"][0]["args"]
    parsed = build_parser().parse_args(args)
    assert parsed.command in {"pipeline", "smoke"}
