# KardioSense research code

[![CI](https://github.com/crisomara/kardiosense-research/actions/workflows/ci.yml/badge.svg)](https://github.com/crisomara/kardiosense-research/actions/workflows/ci.yml)
[![Security](https://github.com/crisomara/kardiosense-research/actions/workflows/security.yml/badge.svg)](https://github.com/crisomara/kardiosense-research/actions/workflows/security.yml)

The final research code behind two KardioSense models, packaged so that anyone can rebuild them
from public data and check the reported results:

- **The run-4 ECG backbone.** One network that reads any subset of the 12 ECG leads and scores six
  classes: normal ECG (NORM), myocardial infarction (MI), atrial fibrillation or flutter (AFIB),
  ST/T changes (STTC), conduction disturbance (CD) and hypertrophy (HYP).
- **The structured office model.** A calibrated logistic model of 10-year cardiovascular death
  from eight measured inputs (age, sex, blood pressure, BMI, smoking, diabetes).

Everything runs from one command line, `kardiosense`: download the data, build the caches, train,
evaluate, choose a lead set, and score an ECG file or a person's inputs. The same package runs on a
laptop, in Docker, or as one Kubernetes Job.

Read `MODEL_CARD.md` for intended use and known limits, and `REPRODUCING.md` for data access,
run order and the expected results, before using or citing anything here.

## Research use only

- This is research software. It is not a medical device and has not been validated for clinical use.
- Do not use it, or any model trained with it, to diagnose or treat anyone, or to make decisions about a patient's care.
- Trained model weights are not distributed in this repository.
- The ECG model has no signal-quality check and no "not an ECG" output: it scores noise and empty
  recordings as if they were heart rhythms, and can call disease on them. Every `predict` result
  carries a warning saying so. See `MODEL_CARD.md`.
- The ECG model gives many false findings. At the default cut-off of 0.5 it reports at least one
  disease on 24 % to 38 % of normal held-out 12-lead records, and on more with fewer leads.

## Quick start

### With pip (Python 3.11)

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.3.0
pip install .
kardiosense smoke
```

`kardiosense smoke` runs every step once on small synthetic data, on CPU, with no download: it
writes caches, trains two seeds for one epoch, scores held-out sources under every lead set,
applies the lead-set rule, scores a WFDB and a CSV record, refuses a flat record, fits the
structured model on a synthetic cohort and scores its fixed test cases. It took 343 s with a peak
of 443 MB of RAM on a busy laptop (30 Nov 2026). Its numbers say nothing about real performance.

### With Docker

```bash
docker build -t kardiosense-research:4.0.0 .
docker run --rm --shm-size=1g kardiosense-research:4.0.0 smoke
```

Volumes, the CUDA build and a full run are in `DOCKER.md`.

### With Kubernetes

Read `DOCKER.md` first. The image is not in any registry: build it, then push it to a registry
your cluster can pull from (and point the overlay at it with `kustomize edit set image`), or load
it into a local kind cluster.

```bash
docker build -t kardiosense-research:4.0.0 .
kind load docker-image kardiosense-research:4.0.0   # local kind cluster; otherwise push it

kubectl apply -k k8s/overlays/smoke    # synthetic data, CPU, a few minutes
kubectl delete -k k8s/overlays/smoke   # the full run reuses the Job and volume names
kubectl apply -k k8s/overlays/gpu      # the full run on one NVIDIA GPU
```

`k8s/base` holds the namespace, two volumes, the run-4 recipe as a ConfigMap and one Job that runs
the whole pipeline. Both overlays create the same Job and volume names, so delete the smoke run
before the full run. The GPU overlay uses the CUDA build of the image, tagged `4.0.0-cu121`
(`DOCKER.md`).

## The full run

```bash
kardiosense pipeline --data DATA --out OUT --device cuda
```

This downloads the public ECG datasets and the NHANES files, builds the caches, checks them against
the recorded run-4 counts, trains seeds 42, 43 and 44, scores the held-out sources, applies the
lead-set rule and fits the structured model. Every step resumes after an interruption. Each step
also exists as its own command (`kardiosense --help`, `REPRODUCING.md` section 3).

What it needs:

- **Disk:** about 60 GB of downloads, about 56 GB of caches and up to 12 GB of scratch, so plan for
  at least 160 GB.
- **GPU:** one NVIDIA GPU. Run 4 trained on a Tesla T4 in 117.5, 128.3 and 136.9 minutes for the
  three seeds. Training on CPU is not practical.
- **RAM:** the caches are memory-mapped, not loaded. The Kubernetes GPU overlay requests 24 GiB
  with a 32 GiB limit for 8 DataLoader workers; shared memory (`/dev/shm`) must be larger than the
  container default of 64 MB.
- **Linux** for training with DataLoader workers.
- **Time:** downloads (CODE-15% alone is 46.3 GB from Zenodo), cache builds and about 6.5 GPU
  hours of training.

Score an ECG file with a checkpoint you trained:

```bash
kardiosense predict record.hea --weights OUT/checkpoints/v31_backbone_r4_seed42.pt
kardiosense predict record.csv --fs 500 --weights OUT/checkpoints/v31_backbone_r4_seed42.pt
```

WFDB records, CSV files with a header row of lead names, and `.npy` arrays (with `--fs` and
`--leads`) are read. Leads are matched by name; missing leads are allowed. A record whose channels
are not named in the 12-lead convention (a CinC 2017 strip names its one lead `ECG`) can be
renamed in channel order with `--leads`, for example `--leads I`.

## What is not here, and why

- **Trained weights.** None are published. Rebuild them with the full run above;
  `kardiosense verify-weights` loads a checkpoint strictly into the packaged model and compares
  it with the three frozen run-4 files recorded in
  `src/kardiosense_research/configs/frozen_backbone_run4.json`. A retrain is never bit-identical,
  so for your own checkpoint read `strict_load` and `recipe_equals_frozen`.
- **Data.** No dataset, record or per-person row is stored here. Every dataset is downloaded from
  its publisher under its own terms (`NOTICE.md`).
- **Product code.** The app, the backend, its signal-quality gate and its lead rules are not part
  of this repository. The models here are the research models only.
- **Exploration.** Earlier experiments, notebooks and comparisons are not part of this release.

## Security

torch is held at 2.3.0, the version this package is tested with. That release has published
advisories, including two about loading untrusted checkpoint files. Only load checkpoints you
trained yourself or obtained from a source you trust. `kardiosense predict --require-frozen`
refuses any file whose SHA-256 is not one of the three frozen run-4 checkpoints before loading it.
In the security workflow, pip-audit reports torch advisories without failing and every other pin
must be clean. Dependency review does fail on a pull request that adds or changes the torch pin.

## Licence and permitted use

The code is licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE).

- You may use, run, change and share it for research, teaching and personal non-commercial purposes. Universities, public research institutes, charities, health organisations and government bodies may use it for any purpose that licence allows, whatever their source of funding.
- Any commercial use needs written permission from Kardiasense Health Technologies first. That includes using the code, or anything built from it, in a product or service, and any use by or for a company.
- To ask for permission, contact Kardiasense Health Technologies at [mail.cardiosense@gmail.com](mailto:mail.cardiosense@gmail.com).
- Versions of this repository whose `LICENSE` file is the Apache License 2.0, including every version published before 25 October 2026, remain under that licence for anyone who received them. Versions whose `LICENSE` file is the PolyForm Noncommercial License 1.0.0 are under that licence.

## Documents

| File | What it holds |
|---|---|
| `REPRODUCING.md` | data access per source, run order, checks that must match, expected results with sources |
| `MODEL_CARD.md` | intended use, training data, results and known limits of both models |
| `NOTICE.md` | dataset licences, attributions and NHANES data use terms |
| `REFERENCES.md` | citations for the datasets and key software |
| `DOCKER.md` | the image, volumes, the CUDA build and the Kubernetes manifests |
| `CONTRIBUTING.md` | code standard and what may never be committed |
| `CITATION.cff` | how to cite this repository |

## Continuous integration

- **CI** (`ci.yml`): Ruff lint and format, a check that no weights or data files are tracked, the
  tests on synthetic data, the smoke run, and both Kubernetes overlays rendered and validated.
- **Docker build** (`docker.yml`): builds the CPU image and runs the smoke run inside it; the CUDA
  image is built on manual dispatch.
- **Security** (`security.yml`, also weekly): gitleaks over the full history, pip-audit, CodeQL,
  dependency review on pull requests, and actionlint.

## Citation

See `CITATION.cff`.
