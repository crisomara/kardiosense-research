# Reproducing the results

This page says how to rebuild the run-4 ECG backbone and the structured office model from public
data, which numbers must come out the same, and which can only come out close.

## 1. Environment

- Python 3.11. Every runtime dependency is pinned exactly in `pyproject.toml` (repeated in
  `requirements.txt`): numpy 1.26.4, scipy 1.12.0, pandas 2.2.2, scikit-learn 1.6.1, optuna 5.0.0,
  torch 2.3.0, wfdb 4.1.2, h5py 3.16.0.
- The package is tested with torch 2.3.0. Run 4 itself trained on a Tesla T4 with torch
  2.11.0+cu130 (run-4 training manifest `run_manifest.json`, fields `gpu` and `torch`).
- wfdb 4.1.2 is the version that built the run-4 caches. A newer wfdb may read two
  Chapman-Shaoxing/Ningbo headers that 4.1.2 could not, which would change the record count of
  `ecg_arrhythmia` (45,053) and with it the split and pos_weight checks below.
- scikit-learn 1.8 removes `CalibratedClassifierCV(cv="prefit")`, which the structured fit uses.
  The Optuna search reproduces the published regularisation strength only with optuna 5.0.0.

Install (CPU):

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.3.0
pip install .
```

For training on an NVIDIA GPU, install torch from `https://download.pytorch.org/whl/cu121`
instead, or use the CUDA image (`DOCKER.md`).

## 2. Data

Every source is openly downloadable with no account and no data-use agreement. Licences and
citations are in `NOTICE.md`. `kardiosense fetch` downloads them into `<raw>/<source>/`;
`kardiosense build-cache` turns them into one cache per row of the second column.

| Raw source | Caches | Role in run 4 | Licence | Download |
|---|---|---|---|---|
| `ptbxl`: PTB-XL 1.0.3 | `ptbxl` | training | CC BY 4.0 | 1.84 GB zip |
| `code15`: CODE-15% 1.0.0 (Zenodo 4916206) | `code15_s1` to `code15_s6` | training | CC BY 4.0 | 46.3 GB, 19 files |
| `challenge2021`: Challenge 2021 1.0.3, four folders | `cpsc_2018`, `cpsc_2018_extra` | training | CC BY 4.0 | mirrored file by file |
| | `georgia`, `incart` | held out | | |
| `ecg_arrhythmia`: Chapman-Shaoxing and Ningbo 1.0.0 | `ecg_arrhythmia` | training | CC BY 4.0 | 2.5 GB zip |
| `samitrop`: SaMi-Trop 1.0.0 (Zenodo 4905618) | `samitrop` | training pool, no usable label (section 6) | CC BY 4.0 | 0.26 GB |
| `cinc2017`: Challenge 2017 1.0.0 | `cinc2017` | training, AFIB only | ODC-BY 1.0 | 0.1 GB |
| `code_test`: CODE-test 1.0.3 (Zenodo 3765780) | `code_test` | held out; also the duplicate check for CODE-15% | CC BY 4.0 | 0.22 GB |
| `sph`: SPH (figshare collection 5779802) | `sph` | held out | CC0 1.0 | 2.3 GB |

Download sizes are what the publishers' servers reported on 30 Nov 2026 (`data/sources.py`).

Use these releases exactly. INCART must come from the Challenge 2021 folder
`st_petersburg_incart`: the original INCART database has no diagnosis codes, so every label would
be zero. Chapman-Shaoxing and Ningbo must come from the PhysioNet `ecg-arrhythmia` 1.0.0 release,
not from the Challenge 2021 `chapman_shaoxing` and `ningbo` folders.

Disk: about 60 GB of raw data (CODE-15% zips are kept, other archives are unpacked and deleted),
about 56 GB of caches, and up to 12 GB of scratch while one CODE-15% shard is built (an unpacked
part plus the spill file). Raw data can be deleted once the caches exist. The structured model
needs 56 NHANES and mortality files, 184,537,613 bytes in all (`src/kardiosense_research/configs/nhanes_files.json`).

## 3. Run order

Each command resumes: finished downloads, caches and seeds are skipped on a rerun.

```bash
kardiosense fetch       --raw-dir DATA/raw
kardiosense build-cache --raw-dir DATA/raw --cache-dir DATA/caches --scratch-dir /fast/local/scratch
kardiosense check       --cache-dir DATA/caches
kardiosense train       --cache-dir DATA/caches --checkpoints OUT/checkpoints --results OUT/results --device cuda
kardiosense evaluate    --cache-dir DATA/caches --checkpoints OUT/checkpoints --results OUT/results --device cuda
kardiosense choose-leads --results OUT/results --write OUT/results/lead_choice.json
kardiosense nhanes-fetch   --data-dir DATA/nhanes
kardiosense structured-fit --data-dir DATA/nhanes --out OUT/structured
```

`kardiosense pipeline --data DATA --out OUT` runs the same steps in this order. Then:

```bash
kardiosense verify-weights OUT/checkpoints/v31_backbone_r4_seed42.pt
kardiosense predict RECORD --weights OUT/checkpoints/v31_backbone_r4_seed42.pt
kardiosense structured-predict --contract OUT/structured/structured_contract.json --input people.json
```

`verify-weights` prints one JSON line per file and exits 0 when every file loads strictly into the
packaged model. A retrain is never bit-identical to the frozen files, so on your own checkpoint
`frozen_run4_seed` is null; the fields to read are `strict_load` and `recipe_equals_frozen`. With
`--require-frozen` it exits 1 unless every file is one of the three frozen run-4 checkpoints.

About `fetch` and `build-cache`:

- `fetch` downloads every source the run-4 caches need. `--sources` or `--caches` limit it to some
  of them. `--cache-dir DATA/caches` skips the sources whose caches are already built, so raw
  files can be deleted once their cache exists. The pipeline passes it.
- Downloads resume after a dropped connection. Zenodo files are checked against their MD5 sums.
- A source that finished gets a `.fetched` file in `<raw>/<source>/`, and a rerun does not
  contact its server again. Delete that file to fetch the source again.
- The Challenge 2021 folders are mirrored with `wget`, which must be installed (the Docker image
  has it). A finished folder gets a `<folder>.mirrored` marker for the same reason.
- When a download does not finish, `fetch` prints one line saying why and exits with code 1.
  Finished files are kept; run the same command again to continue. `build-cache` also exits with
  code 1 and one line when a raw folder or file is missing.

`train` needs Linux when DataLoader workers are used (the default is 8): on platforms that spawn
workers instead of forking them, each worker would copy the memory-mapped caches.

## 4. Numbers that must come out the same

These do not depend on the GPU. `kardiosense check` compares them with the values recorded in
`src/kardiosense_research/configs/run4.json` (`expected`), which were read from the run-4 cache
sidecars and the run-4 training manifest.

| Cache | Records | | Cache | Records |
|---|---:|---|---|---:|
| ptbxl | 17,520 | | cpsc_2018 | 6,877 |
| code15_s1 | 59,859 | | cpsc_2018_extra | 3,453 |
| code15_s2 | 59,903 | | ecg_arrhythmia | 45,053 |
| code15_s3 | 59,878 | | samitrop | 1,631 |
| code15_s4 | 59,878 | | cinc2017 | 8,528 |
| code15_s5 | 59,883 | | georgia | 10,338 |
| code15_s6 | 45,708 | | incart | 72 |
| | | | code_test | 827 |
| | | | sph | 25,770 |

- Split: 385,353 training and 42,818 validation records. The patient-level split draws from one
  random generator (seed 42) source by source in the order of `train_sources`, so that order
  must not change.
- pos_weight over the training split: NORM 0.4146, MI 14.5555, AFIB 19.6497, STTC 2.4195,
  CD 11.7300, HYP 8.2713, CARDIOMYOPATHY 1.0.
- Records per epoch: 124,593 (CODE-15% capped at 40 % of each epoch).

## 5. Expected results

### ECG backbone (run 4)

Held-out sources at 12 leads, AUROC, mean of seeds 42, 43 and 44. Brackets give the 95 %
percentile interval from 200 bootstrap resamples, each resample averaging the seeds. Source: the
run-4 evaluation outputs (per-seed `heldout_by_source.csv` and the interval summary; `kardiosense
evaluate` writes the same tables as `heldout_by_source.csv` and `metrics_summary.csv`). A class
with fewer than 30 known positives or negatives is not scored.

| Source | Records | NORM | MI | AFIB | STTC | CD | HYP |
|---|---:|---|---|---|---|---|---|
| Georgia | 10,338 | 0.871 [0.864, 0.878] | not scored (7 positives) | 0.942 [0.928, 0.954] | 0.845 [0.837, 0.853] | 0.934 [0.929, 0.940] | 0.659 [0.647, 0.671] |
| SPH | 25,770 | 0.906 [0.902, 0.910] | 0.974 [0.963, 0.983] | 1.000 [1.000, 1.000] | 0.953 [0.950, 0.955] | 0.921 [0.915, 0.927] | 0.942 [0.931, 0.954] |
| CODE-test | 827 | not labelled | not labelled | not scored (13 positives) | not labelled | 0.997 [0.994, 0.998] | not labelled |
| INCART | 72 | no class has 30 known positives: nothing is scored | | | | | |

Seed 42 alone, same source: Georgia NORM 0.8707, AFIB 0.9384, STTC 0.8453, CD 0.9355,
HYP 0.6581; SPH NORM 0.9012, MI 0.9745, AFIB 0.9998, STTC 0.9531, CD 0.9207, HYP 0.9390;
CODE-test CD 0.9968.

False findings at the default cut-off. Share of records labelled NORM that get at least one disease
finding (MI, AFIB, STTC, CD or HYP at 0.5 or above), seed 42, with the range over seeds 42 to 44.
Source: an exploratory analysis of the saved run-4 held-out scores, 30 Nov 2026. `evaluate` writes
the per-record scores this share is computed from; no command in this package prints the table.

| Source | Leads | NORM records | Any finding | MI | AFIB | STTC | CD | HYP | Seeds 42 to 44 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Georgia | 12 | 2,862 | 38.4 % | 14.5 % | 0.7 % | 17.6 % | 10.9 % | 9.9 % | 37.6 to 38.7 % |
| Georgia | I, II, V2 | 2,862 | 47.6 % | 14.2 % | 0.8 % | 21.3 % | 11.6 % | 20.7 % | 46.1 to 47.6 % |
| SPH | 12 | 17,005 | 24.0 % | 3.8 % | 0.1 % | 14.3 % | 5.1 % | 3.1 % | 23.1 to 24.0 % |
| SPH | I, II, V2 | 17,005 | 31.0 % | 5.1 % | 0.1 % | 15.4 % | 8.9 % | 5.5 % | 29.0 to 31.0 % |

Validation (in distribution, 12 leads, seed mean, same source): NORM 0.982, MI 0.961, AFIB 0.994,
STTC 0.915, CD 0.977, HYP 0.876. Best epochs and their validation selection AUPRC (macro average
precision without CARDIOMYOPATHY): seed 42 epoch 23 (0.7928), seed 43 epoch 25 (0.7892), seed 44
epoch 24 (0.7938), from `src/kardiosense_research/configs/frozen_backbone_run4.json`.

Training time on one T4: 117.5, 128.3 and 136.9 minutes for seeds 42, 43 and 44 (run-4
`run_manifest.json`).

Lead-set choice (`src/kardiosense_research/configs/lead_configurations_run4.json`, paired bootstrap with 2,000
resamples; source: the run-4 lead decision record and `decision_set` in
`src/kardiosense_research/configs/frozen_backbone_run4.json`):

- R0 (I, II) fails: MI drop on SPH 0.080 [0.062, 0.099].
- R2 (I, II, V5) fails: MI drop on SPH 0.061 [0.045, 0.077].
- 1_II (lead II alone, scored as a floor, never a candidate) fails: drop 0.068 for HYP and 0.191
  for MI.
- Every other shippable set passes. The fewest chest regions among those that pass is two, held by
  R1 (I, II, V1; mean AUROC over the deciding classes 0.8698) and R3 (I, II, V2; 0.8736).
- Recommended: R3_anterior, leads I, II and V2. Its verdicts: AFIB 0.938 [0.926, 0.950] on Georgia
  (floor 0.90); drop from 12 leads for HYP 0.000 [-0.008, 0.009] and CD 0.002 [-0.000, 0.004] on
  Georgia, MI 0.009 [0.004, 0.015] on SPH (limit 0.03).

Tolerance. A retrain cannot be bit-identical (GPU nondeterminism, a different torch, worker
timing). The largest seed-to-seed spread of a held-out 12-lead AUROC in run 4 was 0.0085 (Georgia
AFIB, 0.9384 to 0.9469), so a retrain should land within about 0.01 of the table.

### Structured office model

Source: the manifest of the published fit (generated 20 Sep 2026). On 30 Nov 2026 `kardiosense
nhanes-fetch` and `kardiosense structured-fit` from this package, run on freshly downloaded public
files (every SHA-256 matched `src/kardiosense_research/configs/nhanes_files.json`), reproduced every value in this table to
the last digit with Python 3.11.9, scikit-learn 1.6.1 and optuna 5.0.0. The command writes them to
`structured_fit_manifest.json`.

| Quantity | Value |
|---|---|
| Cohort | 28,896 people aged 30 to 79, NHANES 1999-2000 to 2013-2014, linked to the 2019 mortality files |
| Training frame (10-year horizon, cycles 1999-2000 to 2007-2008, prevalent CVD excluded) | 14,780 people, 332 CVD deaths within 10 years |
| Split train / calibration / test (CRC32 hash of SEQN) | 10,419 / 2,165 / 2,196 |
| Regularisation C (Optuna TPE, seed 42, 20 trials), cross-validated AUROC | 0.8973543284902247, 0.8201 |
| Test AUROC (54 events) | 0.8111 |
| Test AUROC of age alone, same people | 0.7967 |
| Test Brier score, expected calibration error (10 bins) | 0.02325, 0.00876 |
| Refer threshold (sensitivity 0.80 on the calibration split) | 0.01501663702011206 |
| At that threshold on test | sensitivity 0.833 (45 of 54), specificity 0.710, PPV 0.067, NPV 0.994, 30.4 % flagged |
| AUROC on the excluded cycles (temporal check) | 2009-10 at 8 years 0.849 (92 events); 2011-12 at 5 years 0.787 (46); 2013-14 at 5 years 0.797 (52) |

These values hold with the pinned library versions. CDC sometimes re-releases a file; `nhanes-fetch`
then warns that a SHA-256 differs from `src/kardiosense_research/configs/nhanes_files.json`, and the numbers may move.

## 6. Known caveats

- SaMi-Trop records stay in the training pool, but under the run-4 rules they carry no known
  label (their only label, cardiomyopathy, is masked). They still count in the split, pos_weight
  and epoch length, so the source must stay in the list.
- The CODE-15% builder drops any exam whose waveform matches a CODE-test tracing. In run 4 it
  dropped none in any shard. Either the two sets do not overlap or the fingerprint never matches;
  read the CODE-test CD result with that in mind.
- SPH labels are one hospital's clinical reads on one device type. Georgia is the headline AFIB
  result; the SPH AFIB value of 1.000 should be read with that caveat.
- Lead dropout and edge blanking keep their random generators in the dataset object. Each
  DataLoader worker starts from a copy of them, so the number of workers changes the augmentation.
  The default of 8 reproduces run 4.
- The structured contract written here compares risk with an NHANES-fitted peer of the same age
  and sex. A deployment can compare against another population; relative-risk decisions then
  change (`MODEL_CARD.md`).
