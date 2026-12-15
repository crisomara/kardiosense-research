# Contributing

Thank you for helping to check and improve this research code. By contributing you agree that your contribution is published under this repository's licence (`LICENSE`, PolyForm Noncommercial 1.0.0).

## What belongs here

- The final code of the published models, its tests, configuration and documentation, so that other researchers can inspect, rerun and test the methods.
- Aggregate results only: metrics and summary tables.

What never belongs here:

- Trained model weights, fitted contracts or exported models (`.pt`, `.onnx`, `.tflite` and similar).
- Datasets, records, or any row about an individual patient or participant, including in test fixtures and documents.
- Keys, passwords, tokens, email addresses (other than the public contact in `README.md`) or paths from your own machine.
- Exploratory scripts and experiments that no published result depends on.

The commit hooks and CI stop the most common cases, but you are responsible for what you commit. Test data is generated in code (`src/kardiosense_research/data/synthetic.py` and the tests); never commit a data file as a fixture.

## Set up once per clone

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.3.0
pip install -e . -r requirements-ci.txt
pip install pre-commit==4.7.0
pre-commit install
```

## Layout

| Path | What it holds |
|---|---|
| `src/kardiosense_research/data/` | downloads, label crosswalk, cache builders, training datasets, NHANES cohort, synthetic data |
| `src/kardiosense_research/models/` | the ECG backbone and the structured model's guard and scorer |
| `src/kardiosense_research/training/` | loss, training loop, checks, checkpoints, structured fit and contract |
| `src/kardiosense_research/evaluation/` | metrics, held-out scoring, the lead-set rule |
| `src/kardiosense_research/inference/` | record readers, ECG predict, structured predict |
| `src/kardiosense_research/configs/` | the run-4 recipe, lead sets and rule, frozen checkpoint record, NHANES file hashes |
| `src/kardiosense_research/cli.py`, `pipeline.py`, `smoke.py` | the `kardiosense` command line |
| `tests/` | pytest tests on synthetic data |
| `k8s/` | kustomize base and overlays |

## The code standard

| What | Rules | Where they live |
|---|---|---|
| Python | Ruff: errors, likely bugs, import order, modern syntax for Python 3.11, security checks, and a fixed layout (100 columns, double quotes) | `ruff.toml` |
| Every text file | UTF-8, LF line endings, a final newline, no trailing spaces | `.editorconfig` |
| Secrets | No keys or passwords in commits | `.gitleaks.toml` |

A rule is switched off for a file only in `ruff.toml`, with the reason next to it. A `# noqa` comment names the rule and says why. Keep each module short and focused; a change to the recipe goes in `src/kardiosense_research/configs/run4.json`, not in code.

## How it is checked

1. **On your machine.** The hooks run on the files in each commit and fix what they can. If a hook changes a file, the commit stops: look at the change, add the file again and commit again.
2. **In a pull request.** `ci.yml` runs Ruff, checks that no weights or data files are tracked, runs the tests and the smoke run, and renders and validates the Kubernetes manifests. `docker.yml` builds the image and runs the smoke run in it. `security.yml` runs gitleaks, pip-audit, CodeQL, dependency review and actionlint.

Run the same checks locally:

```bash
ruff check . && ruff format --check .
python -m pytest -q
kardiosense smoke
kubectl kustomize k8s/overlays/smoke
```

## Pull requests

- Branch from `main` and open a pull request into `main`.
- Say what changed and why. If a change can alter a reported result, say which number in `REPRODUCING.md` and rerun the checks there.
- Commit messages: a short summary line, then what changed and why.
