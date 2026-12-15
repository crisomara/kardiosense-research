"""Data layer, from nothing to training caches.

- `sources`, `fetch`: the public ECG datasets run 4 used and their resumable download.
- `labels`: label crosswalk v3.1, one mapper per source, each returning labels and a known mask.
- `preprocess`: resample to 500 Hz, first 10 s, band-pass, notch, per-lead z-score.
- `cache_writer`, `build_wfdb`, `build_hdf5`, `build_caches`: one cache per source in one format.
- `dataset`: cache loading with the run-4 label rules, lead masking, split and sampler.
- `nhanes`: the NHANES cohort for the structured office model.
- `synthetic`: small generated data for the tests and the smoke run.
"""
