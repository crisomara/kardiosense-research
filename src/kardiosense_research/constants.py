"""Fixed constants of the run-4 ECG backbone: output classes, lead order, record length.

The class order is the order of the model's outputs and of every label array in a cache. The
crosswalk version is written into every cache sidecar and every checkpoint; a cache or checkpoint
under another version is refused.
"""

from __future__ import annotations

CLASS_LABELS = ("NORM", "MI", "AFIB", "STTC", "CD", "HYP", "CARDIOMYOPATHY")
LEAD_NAMES = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
SAMPLING_RATE_HZ = 500
DURATION_SECONDS = 10
N_SAMPLES = SAMPLING_RATE_HZ * DURATION_SECONDS  # 5000
N_CLASSES = len(CLASS_LABELS)
N_LEADS = len(LEAD_NAMES)
CROSSWALK_VERSION = "v3.1"
CACHE_FORMAT_VERSION = "cache-v3.1"

# Never trained (every label is masked at load), never scored, never selected on, never returned.
MASKED_CLASS = "CARDIOMYOPATHY"
RETURNED_CLASSES = tuple(c for c in CLASS_LABELS if c != MASKED_CLASS)
