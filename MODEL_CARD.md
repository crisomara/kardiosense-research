# Model card

Two models are trained by this code: the run-4 lead-agnostic ECG backbone and the structured
office risk model. Both are research models. Neither is a medical device, and neither has been
validated for clinical use. Numbers below come from `REPRODUCING.md`, which names the source of
each one.

## 1. Run-4 ECG backbone

### What it is

- Input: a 10 s ECG at 500 Hz in the 12-lead order I, II, III, aVR, aVL, aVF, V1 to V6, any subset
  of leads present, plus a 12-value presence mask. Absent leads are zeros.
- Preprocessing: resample the whole record to 500 Hz, keep the first 5,000 samples (or pad the end
  with zeros), band-pass 0.5 to 40 Hz, notch 50 Hz, z-score each lead. A lead whose standard
  deviation is below 1e-3 counts as absent; still runs at either end are set to zero.
- Network: a 1-D convolutional stem and four residual blocks, multi-head self-attention, attention
  pooling to a 256-value embedding, the lead mask projected and joined to it, and a two-layer head.
  2,241,512 parameters (`models/ecg.py`).
- Outputs: probabilities for NORM, MI, AFIB, STTC, CD and HYP. The network also has a
  CARDIOMYOPATHY output. It was never trained (every label for it is masked) and `predict` never
  returns it.
- Training: the run-4 recipe in `src/kardiosense_research/configs/run4.json`: masked binary
  cross-entropy (unlabelled classes do not count), AdamW, 25 epochs, random lead subsets and lead
  sets during training so one model serves any lead subset, three seeds (42, 43, 44), best epoch
  chosen on validation.

### Training and test data

Training pool (428,171 records before the 90/10 patient-level split): PTB-XL, CODE-15%, CPSC 2018
and its extra set, Chapman-Shaoxing and Ningbo, SaMi-Trop and PhysioNet/CinC 2017. Held out, never
trained on: Georgia, SPH, CODE-test and INCART. Each source labels only some classes; the loss
ignores a class a source did not label. Recording sites are in Germany, Brazil, China, Russia and
the United States. No source is from sub-Saharan Africa. Details and licences: `REPRODUCING.md`
section 2 and `NOTICE.md`.

### Results (held out, 12 leads, mean of three seeds)

| Class | Georgia | SPH |
|---|---|---|
| NORM | 0.871 | 0.906 |
| MI | not scored (7 positives) | 0.974 |
| AFIB | 0.942 | 1.000 (see limits) |
| STTC | 0.845 | 0.953 |
| CD | 0.934 | 0.921 |
| HYP | 0.659 | 0.942 |

AUROC with 95 % intervals, per-seed values and CODE-test are in `REPRODUCING.md` section 5. The
pre-registered lead-set rule recommends leads I, II and V2 (R3_anterior). With that set, AFIB on
Georgia is 0.938, and the drop from 12 leads is at most 0.009 for MI, CD and HYP.

### Intended use

Research only: to study how a single network behaves across lead subsets and data sources, and to
check the reported results. Not for diagnosing, triaging or treating anyone.

### Known limits

- **No signal-quality gate.** The model has no "not an ECG" output. It scores noise, a detached
  lead or an empty recording as if it were a heart rhythm, and it can call disease on them. On
  random Gaussian input the frozen seed-43 checkpoint gave an MI probability of 0.747 with all 12
  leads present and 0.657 with only leads I, II and III present (`torch.manual_seed(0)`,
  `randn(2, 12, 5000)`, records 1 and 2, the absent leads of record 2 set to zero). Any use on real devices
  needs a quality check that refuses recordings without clear heartbeats before the model runs.
  This package does not include one. `predict` only refuses records where every lead is flat or
  missing, and prints a warning with every result.
- **Many false findings at 0.5.** `predict` calls a class at probability 0.5. At that cut-off the
  seed-42 model gives at least one disease finding on 38.4 % of the normal records in Georgia and
  24.0 % in SPH with 12 leads, and on 47.6 % and 31.0 % with leads I, II and V2. Most come from
  STTC, MI, CD and HYP; AFIB is called on less than 1 % of them. Normal means labelled NORM by the
  label crosswalk, so some of these records may hold an abnormality the crosswalk does not cover.
  The full table is in `REPRODUCING.md` section 5.
- **Thresholds are not calibrated for any population.** The 0.5 cut-off was not tuned, and
  cut-offs do not carry over: cut-offs set on SPH to flag 10 % of normal records flagged 26.2 % in
  Georgia with 12 leads. Any use on a new population needs cut-offs set on its own recordings.
- **HYP is weak on Georgia (0.659)** because the per-lead z-score removes absolute voltage, which
  voltage criteria for hypertrophy rely on.
- **MI could not be tested on Georgia**, which has 7 infarction labels. The MI result rests on SPH.
- **SPH labels** are one hospital's reads on one device type; the SPH AFIB value of 1.000 should
  not be read as typical.
- **Source signature.** The training sources differ in device, filtering and labelling practice,
  and the model has not fully separated disease from recording setup. In the run-4 analysis a
  linear probe on the 256-value embedding recovered the source family of a validation record at a
  balanced accuracy of 0.62 (mean of three seeds), where chance is 0.20. Part of a score can
  reflect where a record came from. The probe is not part of this package.
- **Fewer leads, lower accuracy.** Results with fewer than 12 leads depend on which leads are
  present; two-lead sets lose up to 0.08 AUROC for MI (`REPRODUCING.md` section 5).
- **Population.** No training or test data come from Africa or from wearable or single-lead
  consumer devices other than the CinC 2017 rhythm strips.

## 2. Structured office model

### What it is

- Inputs: age (years), sex (1 male, 0 female), systolic and diastolic blood pressure (mmHg, mean of
  two seated readings), BMI (kg/m^2), current smoking, ever smoking and diabetes (0 or 1).
  Optional: fasting glucose in mmol/L (7.0 or more sets diabetes to 1) and prior cardiovascular
  disease (0 or 1).
- Model: logistic regression (L2) on the eight inputs plus age squared and log systolic pressure,
  standardised, with Platt calibration. Output: probability of cardiovascular death within 10
  years, and relative risk against a peer of the same age and sex.
- Decision rules: refer when prior cardiovascular disease is reported, the probability is at least
  0.01502, or the relative risk is at least 3; recheck when the relative risk is at least 2, an
  input was out of range and clipped, or a required input was missing; reassure otherwise.

### Data and results

NHANES 1999-2000 to 2007-2008 linked to the 2019 public-use mortality files, ages 30 to 79,
people with prevalent cardiovascular disease excluded: 14,780 people and 332 cardiovascular
deaths within 10 years. Test AUROC 0.811 (54 events), Brier score 0.023. At the refer threshold
the test sensitivity is 0.833 and specificity 0.710. Full table and source: `REPRODUCING.md`
section 5.

### Intended use

Research only: to study a measured-input office risk model and to check the reported results.

### Known limits

- **Population.** Fitted and tested on the US population surveyed by NHANES between 1999 and 2008.
  It has not been validated against outcomes in any African population. Its probabilities are
  calibrated to US cardiovascular deaths in that period.
- **Small gain over age.** Age alone ranks the same test people almost as well: AUROC 0.797,
  against 0.811 for the model. With 54 test events this difference is uncertain. At the refer
  threshold about 15 people are flagged for each one who died of cardiovascular disease within 10
  years.
- **Peer baseline.** The relative risk here compares with an NHANES-fitted peer. A deployment that
  compares with another population's peer gets different relative risks, and decisions that
  depend on relative risk can change.
- **Units.** Fasting glucose must be in mmol/L. A value in mg/dL (for example 95) is read as 95
  mmol/L and sets diabetes to 1. There is no unit check.
- **Missing inputs** are filled with the training median and force at least a recheck.
- **Public-use mortality data** contain perturbed values for some decedents (`NOTICE.md`).

## 3. What is not in this repository

- Trained weights and the fitted structured contract. They can be rebuilt from public data with
  this code (`REPRODUCING.md`).
- Datasets and per-record outputs.
- The product: app, backend, signal-quality gate and lead rules used in any deployment.
