"""Global paths and experimental constants.

All stages share one configuration so that windowing, class order, random
seeds and the subject-wise split can never drift between assignments.
"""

from __future__ import annotations

import json
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
SOL_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = SOL_ROOT.parent

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "WISDM_ar_v1.1_raw.txt"
BASELINE_REPORT = PROJECT_ROOT / "outputs" / "pt1_final_report.json"

CONFIG_DIR = SOL_ROOT / "configs"
RESULTS_DIR = SOL_ROOT / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"
CACHE_DIR = RESULTS_DIR / "cache"
MODELS_DIR = SOL_ROOT / "models"
SPLIT_PATH = CONFIG_DIR / "split_v1.json"

for _directory in (METRICS_DIR, FIGURES_DIR, TABLES_DIR, CACHE_DIR, MODELS_DIR):
    _directory.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Dataset and windowing
# --------------------------------------------------------------------------
DATASET_NAME = "WISDM Activity Prediction v1.1 (smartphone accelerometer)"

# Canonical class order used everywhere (alphabetical, identical to the
# existing PT1 baseline so that confusion matrices are directly comparable).
CLASS_ORDER = [
    "Downstairs",
    "Jogging",
    "Sitting",
    "Standing",
    "Upstairs",
    "Walking",
]
CLASS_INDEX = {name: i for i, name in enumerate(CLASS_ORDER)}
N_CLASSES = len(CLASS_ORDER)

WINDOW_SIZE = 51          # samples (~2.55 s at 20 Hz)
STEP_SIZE = 26            # samples (~1.3 s at 20 Hz)
SAMPLING_RATE_HZ = 20.0   # nominal sampling frequency of WISDM v1.1

SEED = 42

# --------------------------------------------------------------------------
# Subject-wise split (fixed, loaded from configs/split_v1.json)
# --------------------------------------------------------------------------
_DEFAULT_SPLIT = {
    "train": ["1", "10", "11", "12", "13", "14", "19", "22", "23", "25", "26",
              "27", "28", "3", "30", "31", "34", "35", "36", "6", "7"],
    "validation": ["15", "16", "18", "2", "32", "8"],
    "test": ["17", "20", "21", "24", "29", "33", "4", "5", "9"],
}


def load_split() -> dict[str, list[str]]:
    """Return the frozen subject-wise split {train, validation, test}."""
    if SPLIT_PATH.exists():
        with SPLIT_PATH.open("r", encoding="utf-8") as stream:
            split = json.load(stream)
        return {key: [str(value) for value in split[key]]
                for key in ("train", "validation", "test")}
    return {key: list(values) for key, values in _DEFAULT_SPLIT.items()}


SPLIT = load_split()


def split_indices(subjects):
    """Map a subject array onto boolean masks for the three partitions."""
    import numpy as np

    subjects = np.asarray(subjects).astype(str)
    masks = {}
    for name, ids in SPLIT.items():
        masks[name] = np.isin(subjects, np.asarray(ids, dtype=str))
    return masks


def cache_path(window_size: int = WINDOW_SIZE, step_size: int = STEP_SIZE,
               feature_set: str = "base") -> Path:
    return CACHE_DIR / f"wisdm_w{window_size}_s{step_size}_{feature_set}.npz"
