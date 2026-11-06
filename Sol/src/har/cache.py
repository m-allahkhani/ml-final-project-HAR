"""Dataset caching helpers.

Building the window tensor and the feature matrices is the only expensive
part of the classical pipeline. ``build_dataset.py`` runs it once and stores
an ``.npz`` archive under ``results/cache/``; every notebook and experiment
script then loads the cache instead of re-parsing the 1.09M-row raw file.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import (CACHE_DIR, STEP_SIZE, WINDOW_SIZE, cache_path)
from .data import WindowSet, make_windows, load_wisdm
from .features import extract_features


def save_windows(windows: WindowSet, features: dict[str, np.ndarray],
                 path: Path | None = None) -> Path:
    path = Path(path) if path is not None else cache_path(
        windows.window_size, windows.step_size, "all")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        X=windows.X,
        labels=windows.labels,
        subjects=windows.subjects,
        activity_segment=windows.activity_segment,
        recording_segment=windows.recording_segment,
        start_time=windows.start_time,
        end_time=windows.end_time,
        **{f"features_{key}": value for key, value in features.items()},
    )
    return path


def load_windows(path: Path | None = None) -> WindowSet:
    path = Path(path) if path is not None else cache_path(feature_set="all")
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run: python Sol/scripts/build_dataset.py")
    with np.load(path, allow_pickle=False) as archive:
        return WindowSet(
            X=archive["X"], labels=archive["labels"], subjects=archive["subjects"],
            activity_segment=archive["activity_segment"],
            recording_segment=archive["recording_segment"],
            start_time=archive["start_time"], end_time=archive["end_time"],
            window_size=WINDOW_SIZE, step_size=STEP_SIZE,
        )


def load_features(feature_set: str = "base", path: Path | None = None) -> np.ndarray:
    path = Path(path) if path is not None else cache_path(feature_set="all")
    with np.load(path, allow_pickle=False) as archive:
        key = f"features_{feature_set}"
        if key not in archive:
            raise KeyError(f"{key} missing from cache {path}; rebuild the cache.")
        return archive[key]


def load_dataset(feature_set: str = "base"):
    """Return (windows, feature_matrix) from the cache."""
    windows = load_windows()
    return windows, load_features(feature_set)


def build(raw_path=None, window_size: int = WINDOW_SIZE, step_size: int = STEP_SIZE,
          feature_sets=("base", "extended"), verbose: bool = True):
    """Parse the raw file, make windows, extract features and write the cache."""
    frame = load_wisdm(raw_path)
    if verbose:
        print(f"records={len(frame):,} participants={frame['user_id'].nunique()}")
    windows = make_windows(frame, window_size=window_size, step_size=step_size)
    if verbose:
        print(f"windows={len(windows):,} shape={windows.X.shape[1:]}")
    features = {}
    for name in feature_sets:
        features[name] = extract_features(windows.X, name)
        if verbose:
            print(f"features[{name}]={features[name].shape}")
    path = save_windows(windows, features, cache_path(window_size, step_size, "all"))
    if verbose:
        print(f"cached: {path} ({path.stat().st_size / 1e6:.1f} MB)")
    return frame, windows, features, path
