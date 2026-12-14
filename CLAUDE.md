# CLAUDE.md

Instructions for Claude Code sessions in this repository. They match `CONTRIBUTING.md`; read it for the full standard.

## What this repository is

Public, research-only code (PolyForm Noncommercial 1.0.0) for the run-4 ECG backbone and the structured office model, packaged as `kardiosense_research` with one command line, `kardiosense`, a Docker image and Kubernetes manifests. Keep it clean and short: final code only, no dead code, no commented-out experiments, no exploratory scripts.

## Never commit

- Model weights, fitted contracts or exported models, datasets, or records.
- Any per-record patient or participant row, including in test fixtures and documents. Generate test data in code.
- Keys, passwords, tokens, email addresses (other than the public contact in `README.md`) or local paths.

## Writing code

- Follow `ruff.toml` and `.editorconfig`. Before committing, run `pre-commit run --files <the files you changed>` and keep its fixes.
- Python 3.11, 100 columns, double quotes, sorted imports. Keep modules short and focused.
- Recipe values live in `src/kardiosense_research/configs/`. `k8s/base/run4.json` and `k8s/base/lead_configurations_run4.json` are copies of the packaged files; change both together (`tests/test_packaging.py` checks it).
- Runtime pins live in `pyproject.toml` and are repeated in `requirements.txt`; change both together.
- Each code change comes with a test on synthetic data; run `python -m pytest -q` and `kardiosense smoke`.

## Git

- Open pull requests into `main`. Never merge, force-push or rewrite history without the owner's explicit go-ahead.
- Keep the Co-Authored-By line at the end of commit messages.

## Writing documents

Documents for outside readers use plain prose: short sentences, no em dashes, no filler. Every number can be traced to a named file or run.
