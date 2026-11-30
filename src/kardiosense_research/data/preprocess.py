"""Signal preprocessing shared by the cache build, training and prediction.

`preprocess_ecg` is what every cached record went through: resample the whole record to 500 Hz,
keep the first 5,000 samples (or zero-pad the end), then per lead a zero-phase Butterworth
band-pass (order 4, 0.5 to 40 Hz) and a 50 Hz notch (Q 30), then a z-score per lead over time.
The order matters: resampling after cutting gives different edges.

`v31_model_input` is what the training dataset did to a record before the model saw it: a lead
whose standard deviation is below 1e-3 is marked absent and zeroed, then a still run of at least
25 samples at either end (across every present lead) is set to exactly 0.
"""

from __future__ import annotations

import numpy as np
from scipy import signal as scipy_signal

from kardiosense_research.constants import LEAD_NAMES, N_SAMPLES, SAMPLING_RATE_HZ

DEFAULT_NOTCH_HZ = 50.0
DEFAULT_BANDPASS_HZ = (0.5, 40.0)
DEFAULT_FILTER_ORDER = 4

FLAT_LEAD_STD = 1e-3
EDGE_TOLERANCE = 1e-3
EDGE_MIN_RUN = 25  # samples, 50 ms at 500 Hz

# Some sources write "AVR", "AVL", "AVF"; the model's lead order uses "aVR", "aVL", "aVF".
_LEAD_NAME_CASE_MAP = {name.upper(): name for name in LEAD_NAMES}


def normalize_lead_names(lead_names: list[str]) -> list[str]:
    """Map lead names to the model's capitalisation; unrecognised names pass through unchanged."""
    return [_LEAD_NAME_CASE_MAP.get(name.upper(), name) for name in lead_names]


def zscore_ecg(ecg: np.ndarray, axis: int = -1, eps: float = 1e-6) -> np.ndarray:
    mean = ecg.mean(axis=axis, keepdims=True)
    std = ecg.std(axis=axis, keepdims=True)
    return (ecg - mean) / (std + eps)


def make_bandpass_filter(
    lowcut: float = DEFAULT_BANDPASS_HZ[0],
    highcut: float = DEFAULT_BANDPASS_HZ[1],
    fs: int = SAMPLING_RATE_HZ,
    order: int = DEFAULT_FILTER_ORDER,
):
    nyquist = 0.5 * fs
    return scipy_signal.butter(order, [lowcut / nyquist, highcut / nyquist], btype="band")


def make_notch_filter(
    freq: float = DEFAULT_NOTCH_HZ, fs: int = SAMPLING_RATE_HZ, quality: float = 30.0
):
    return scipy_signal.iirnotch(freq / (0.5 * fs), quality)


def resample_ecg(
    ecg: np.ndarray, source_fs: float, target_fs: int = SAMPLING_RATE_HZ
) -> np.ndarray:
    """Resample a (timesteps, leads) signal from source_fs to target_fs (no-op when they are equal)."""
    if source_fs == target_fs:
        return ecg
    target_len = round(ecg.shape[0] * target_fs / source_fs)
    return scipy_signal.resample(ecg, target_len, axis=0).astype(np.float32)


def select_leads_by_name(
    ecg: np.ndarray,
    available_lead_names: list[str],
    wanted_lead_names: tuple[str, ...] | list[str] = LEAD_NAMES,
) -> tuple[np.ndarray, np.ndarray]:
    """Select and reorder columns of a (timesteps, leads) signal by lead name.

    Returns (signal (timesteps, len(wanted)), mask (len(wanted),)); a wanted lead that is not
    available is zero-filled with mask 0.
    """
    timesteps = ecg.shape[0]
    out = np.zeros((timesteps, len(wanted_lead_names)), dtype=np.float32)
    mask = np.zeros(len(wanted_lead_names), dtype=np.float32)
    name_to_col = {name: i for i, name in enumerate(available_lead_names)}
    for out_idx, name in enumerate(wanted_lead_names):
        source_idx = name_to_col.get(name)
        if source_idx is not None:
            out[:, out_idx] = ecg[:, source_idx]
            mask[out_idx] = 1.0
    return out, mask


def preprocess_ecg(
    signal: np.ndarray,
    source_fs: float = SAMPLING_RATE_HZ,
    target_fs: int = SAMPLING_RATE_HZ,
    n_samples: int = N_SAMPLES,
    bandpass_hz: tuple[float, float] = DEFAULT_BANDPASS_HZ,
    notch_hz: float | None = DEFAULT_NOTCH_HZ,
    filter_order: int = DEFAULT_FILTER_ORDER,
) -> np.ndarray:
    """Clean a raw (timesteps, n_leads) signal; returns (n_samples, n_leads) float32, z-scored per lead."""
    # A copy: the filter loop below writes into this array.
    signal = np.array(signal, dtype=np.float32, copy=True)
    signal = resample_ecg(signal, source_fs=source_fs, target_fs=target_fs)

    if signal.shape[0] < n_samples:
        pad = np.zeros((n_samples - signal.shape[0], signal.shape[1]), dtype=np.float32)
        signal = np.vstack([signal, pad])
    else:
        signal = signal[:n_samples]

    bp_b, bp_a = make_bandpass_filter(
        bandpass_hz[0], bandpass_hz[1], fs=target_fs, order=filter_order
    )
    notch_b, notch_a = (
        make_notch_filter(notch_hz, fs=target_fs) if notch_hz is not None else (None, None)
    )

    for lead in range(signal.shape[1]):
        lead_signal = scipy_signal.filtfilt(bp_b, bp_a, signal[:, lead])
        if notch_b is not None:
            lead_signal = scipy_signal.filtfilt(notch_b, notch_a, lead_signal)
        signal[:, lead] = lead_signal

    return zscore_ecg(signal, axis=0, eps=1e-8)


def neutralise_flat_edges(
    signal: np.ndarray,
    mask: np.ndarray,
    tolerance: float = EDGE_TOLERANCE,
    min_run: int = EDGE_MIN_RUN,
) -> np.ndarray:
    """Set a flat run at either end of a (timesteps, leads) record (all present leads still) to exactly 0.

    Zero padding becomes a constant after z-scoring, a different one in every record. Runs shorter
    than `min_run` samples are left alone. A record with no moving sample at all becomes zeros.
    """
    present = mask > 0
    if not present.any():
        return signal
    still = (np.abs(np.diff(signal[:, present], axis=0)) < tolerance).all(axis=1)
    moving = np.flatnonzero(~still)
    if len(moving) == 0:
        return np.zeros_like(signal)
    head, tail = int(moving[0]), len(still) - 1 - int(moving[-1])
    signal = signal.copy()
    if head >= min_run:
        signal[: head + 1] = 0.0
    if tail >= min_run:
        signal[int(moving[-1]) + 1 :] = 0.0  # moving[-1] is the last diff that moved
    return signal


def v31_model_input(signal: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mark flat leads absent and zero them, then zero flat runs at either end.

    `signal` is (timesteps, 12) from `preprocess_ecg` and `select_leads_by_name`, `mask` (12,).
    Returns new arrays; a record whose leads are all flat comes back with an all-zero mask.
    """
    mask = np.asarray(mask, dtype=np.float32).copy()
    mask[signal.std(axis=0) < FLAT_LEAD_STD] = 0.0
    signal = (signal * (mask > 0)[None, :]).astype(np.float32)
    return neutralise_flat_edges(signal, mask), mask
