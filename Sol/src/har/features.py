"""Statistical window features.

Two feature sets are provided:

``base`` (33 features)
    Exact re-implementation of the baseline feature vector used by
    ``src/har_poc/features.py`` so that PT1 can be reproduced and every later
    stage is comparable with the reported baseline.

``extended`` (45 features)
    ``base`` plus shape and cadence descriptors: per-axis skewness, kurtosis,
    zero-crossing rate and dominant frequency (Hz).  These are motivated in
    PT2: the class-conditional Gaussian models only see first and second
    moments, while skewness/kurtosis capture gait asymmetry and cadence
    separates walking/jogging from stair climbing.

All functions are vectorised over windows, which is required because the
dataset produces ~36k windows.
"""

from __future__ import annotations

import numpy as np

from .config import SAMPLING_RATE_HZ

AXES = ("x", "y", "z")
BASE_STATS = ("mean", "std", "min", "max", "median", "iqr", "rms", "mad")
EXTRA_STATS = ("skew", "kurtosis", "zcr", "dominant_hz")


def feature_names(feature_set: str = "base") -> list[str]:
    names = [f"{axis}_{stat}" for axis in AXES for stat in BASE_STATS]
    names += ["magnitude_mean", "magnitude_std", "magnitude_min", "magnitude_max",
              "magnitude_rms", "xy_corr", "xz_corr", "yz_corr",
              "signal_magnitude_area"]
    if feature_set == "extended":
        names += [f"{axis}_{stat}" for axis in AXES for stat in EXTRA_STATS]
    return names


def _correlation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_centered = a - a.mean(axis=1, keepdims=True)
    b_centered = b - b.mean(axis=1, keepdims=True)
    numerator = (a_centered * b_centered).sum(axis=1)
    denominator = np.sqrt((a_centered ** 2).sum(axis=1) * (b_centered ** 2).sum(axis=1))
    safe = denominator > 1e-12
    return np.where(safe, numerator / np.where(safe, denominator, 1.0), 0.0)


def extract_features(windows: np.ndarray, feature_set: str = "base") -> np.ndarray:
    """Compute the feature matrix for an array of shape (n, time, 3)."""
    windows = np.asarray(windows, dtype=np.float64)
    if windows.ndim != 3 or windows.shape[2] != 3:
        raise ValueError("Expected windows with shape (n_windows, time_steps, 3).")
    if not np.isfinite(windows).all():
        raise ValueError("Windows contain NaN or infinite values.")

    n = windows.shape[0]
    columns: list[np.ndarray] = []
    for axis in range(3):
        values = windows[:, :, axis]
        q25, q75 = np.percentile(values, [25, 75], axis=1)
        median = np.median(values, axis=1)
        columns.extend([
            values.mean(axis=1),
            values.std(axis=1),
            values.min(axis=1),
            values.max(axis=1),
            median,
            q75 - q25,
            np.sqrt(np.mean(values ** 2, axis=1)),
            np.median(np.abs(values - median[:, None]), axis=1),
        ])

    magnitude = np.linalg.norm(windows, axis=2)
    columns.extend([
        magnitude.mean(axis=1),
        magnitude.std(axis=1),
        magnitude.min(axis=1),
        magnitude.max(axis=1),
        np.sqrt(np.mean(magnitude ** 2, axis=1)),
        _correlation(windows[:, :, 0], windows[:, :, 1]),
        _correlation(windows[:, :, 0], windows[:, :, 2]),
        _correlation(windows[:, :, 1], windows[:, :, 2]),
        np.mean(np.sum(np.abs(windows), axis=2), axis=1),
    ])

    if feature_set == "extended":
        centered = windows - windows.mean(axis=1, keepdims=True)
        std = windows.std(axis=1)
        third = np.mean(centered ** 3, axis=1)
        fourth = np.mean(centered ** 4, axis=1)
        variance = std ** 2
        safe_var = np.where(variance > 1e-12, variance, 1.0)
        skew = np.where(variance > 1e-12, third / safe_var ** 1.5, 0.0)
        kurtosis = np.where(variance > 1e-12, fourth / safe_var ** 2 - 3.0, 0.0)

        signs = np.sign(windows)
        zcr = np.mean(signs[:, 1:, :] * signs[:, :-1, :] < 0, axis=1)

        spectrum = np.abs(np.fft.rfft(centered, axis=1))
        frequencies = np.fft.rfftfreq(windows.shape[1], d=1.0 / SAMPLING_RATE_HZ)
        dominant = frequencies[np.argmax(spectrum[:, 1:, :], axis=1) + 1]

        for axis in range(3):
            columns.extend([skew[:, axis], kurtosis[:, axis], zcr[:, axis],
                            dominant[:, axis]])

    matrix = np.column_stack(columns).astype(np.float32)
    if matrix.shape[0] != n or matrix.shape[1] != len(feature_names(feature_set)):
        raise AssertionError("Feature matrix shape does not match feature names.")
    return matrix


def extract_window_features(window: np.ndarray, feature_set: str = "base") -> np.ndarray:
    """Convenience wrapper for a single (time, 3) window."""
    return extract_features(np.asarray(window)[None, ...], feature_set)[0]
