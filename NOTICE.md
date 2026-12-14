# Notice: third-party data

This repository holds code only. It contains no dataset, no record and no trained weights. The
`kardiosense fetch` and `kardiosense nhanes-fetch` commands download each dataset from its
publisher. Each dataset stays under its own licence and terms, which are separate from the licence
of this code (`LICENSE`). If you publish results produced with this code, cite the datasets below.

Licences and DOIs were checked on the publishers' pages on 30 Nov 2026.

## ECG datasets (run-4 backbone)

| Dataset | Used as | Licence | Cite |
|---|---|---|---|
| PTB-XL 1.0.3 | training | CC BY 4.0 | Wagner P, Strodthoff N, Bousseljot R, Samek W, Schaeffter T. PTB-XL, a large publicly available electrocardiography dataset (version 1.0.3). PhysioNet, 2022. https://doi.org/10.13026/kfzx-aw45. And: Wagner P, et al. PTB-XL, a large publicly available electrocardiography dataset. Scientific Data 7, 154 (2020). https://doi.org/10.1038/s41597-020-0495-6 |
| CODE-15% 1.0.0 | training | CC BY 4.0 | Ribeiro AH, Paixao GMM, Lima EM, Horta Ribeiro M, Pinto Filho MM, Gomes PR, Oliveira DM, Meira Jr W. CODE-15%: a large scale annotated dataset of 12-lead ECGs. Zenodo, 2021. https://doi.org/10.5281/zenodo.4916206 |
| PhysioNet/CinC Challenge 2021 1.0.3 (folders `cpsc_2018`, `cpsc_2018_extra`, `georgia`, `st_petersburg_incart`) | training (CPSC 2018 and its extra set); held out (Georgia, INCART) | CC BY 4.0 | Reyna M, Sadr N, Gu A, Perez Alday EA, Liu C, Seyedi S, Shah A, Clifford G. Will Two Do? Varying Dimensions in Electrocardiography: The PhysioNet/Computing in Cardiology Challenge 2021 (version 1.0.3). PhysioNet, 2022. https://doi.org/10.13026/34va-7q14. And the original publication: Reyna MA, et al. Computing in Cardiology 2021 |
| A large scale 12-lead ECG database for arrhythmia study 1.0.0 (Chapman-Shaoxing and Ningbo) | training | CC BY 4.0 | Zheng J, Guo H, Chu H. A large scale 12-lead electrocardiogram database for arrhythmia study (version 1.0.0). PhysioNet, 2022. https://doi.org/10.13026/wgex-er52. And: Zheng J, et al. Optimal Multi-Stage Arrhythmia Classification Approach. Scientific Reports 10 (2020) |
| SaMi-Trop 1.0.0 | in the training pool (every label is masked by the run-4 rules, see `MODEL_CARD.md`) | CC BY 4.0 | Ribeiro ALP, Ribeiro AH, Paixao GMM, et al. Sami-Trop: 12-lead ECG traces with age and mortality annotations. Zenodo, 2021. https://doi.org/10.5281/zenodo.4905618 |
| PhysioNet/CinC Challenge 2017 1.0.0 | training (AFIB only) | Open Data Commons Attribution License 1.0 | Clifford GD, Liu C, Moody B, Lehman LH, Silva I, Li Q, Johnson AE, Mark RG. AF classification from a short single lead ECG recording: The PhysioNet/Computing in Cardiology Challenge 2017. Computing in Cardiology 2017. https://doi.org/10.22489/CinC.2017.065-469. Data: https://doi.org/10.13026/d3hm-sf11 |
| CODE-test 1.0.3 | held out | CC BY 4.0 | Ribeiro AH, Ribeiro MH, Paixao GM, et al. CODE-test: An annotated 12-lead ECG dataset. Zenodo, 2020. https://doi.org/10.5281/zenodo.3765780. And: Ribeiro AH, et al. Automatic diagnosis of the 12-lead ECG using a deep neural network. Nature Communications 11, 1760 (2020). https://doi.org/10.1038/s41467-020-15432-4 |
| SPH 12-lead ECG database | held out | CC0 1.0 (no attribution required; cited anyway) | Liu H, et al. A large-scale multi-label 12-lead electrocardiogram database with standardized diagnostic statements. figshare, 2022. https://doi.org/10.6084/m9.figshare.c.5779802.v1. And: Scientific Data 9, 272 (2022). https://doi.org/10.1038/s41597-022-01403-5 |

PhysioNet asks that work using its data also cite: Goldberger AL, Amaral LAN, Glass L, Hausdorff
JM, Ivanov PC, Mark RG, Mietus JE, Moody GB, Peng CK, Stanley HE. PhysioBank, PhysioToolkit, and
PhysioNet: Components of a new research resource for complex physiologic signals. Circulation
101(23), e215-e220 (2000). https://doi.org/10.1161/01.CIR.101.23.e215

## NHANES and the Linked Mortality Files (structured office model)

- National Health and Nutrition Examination Survey, cycles 1999-2000 to 2013-2014, files DEMO,
  BPX, BMX, DIQ, SMQ and MCQ. Produced by the US National Center for Health Statistics (NCHS).
- NHANES Public-use Linked Mortality Files, 2019 release (follow-up to 31 December 2019). Produced
  by NCHS.

These are US federal government works and are in the public domain in the United States. NCHS
sets data use restrictions for its public-use files: use them for statistical reporting and
analysis only, make no attempt to learn the identity of any person in the data, and do not link
the data with other data to identify anyone. Read the full restrictions on the NCHS website before
you use the data.

The public-use mortality files contain perturbed values for some records: NCHS substitutes a
synthetic cause of death or follow-up time for selected decedents to limit disclosure risk.
Results from this code belong to the public-use 2019 release and can differ from results on the
restricted-use files.

Cite:

- Centers for Disease Control and Prevention (CDC), National Center for Health Statistics (NCHS).
  National Health and Nutrition Examination Survey Data, 1999-2014. Hyattsville, MD: U.S.
  Department of Health and Human Services, Centers for Disease Control and Prevention.
- National Center for Health Statistics. Office of Analysis and Epidemiology. Public-use Linked
  Mortality Files, 2019. Hyattsville, Maryland. https://www.cdc.gov/nchs/data-linkage/mortality-public.htm
