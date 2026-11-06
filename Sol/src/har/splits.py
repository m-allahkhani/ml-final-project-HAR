"""Subject-wise split utilities with explicit leakage checks.

The split itself is frozen in ``configs/split_v1.json`` and loaded through
``har.config``.  Nothing in this module ever re-draws a split at run time:
reproducibility is a hard requirement of the evaluation protocol.
"""

from __future__ import annotations

import json

import numpy as np

from .config import SPLIT, SPLIT_PATH


def split_masks(subjects) -> dict[str, np.ndarray]:
    """Boolean masks for train / validation / test, with leakage assertions."""
    subjects = np.asarray(subjects).astype(str)
    masks = {name: np.isin(subjects, np.asarray(ids, dtype=str))
             for name, ids in SPLIT.items()}

    train_ids = set(SPLIT["train"])
    val_ids = set(SPLIT["validation"])
    test_ids = set(SPLIT["test"])
    assert not (train_ids & val_ids), "participant leakage train/validation"
    assert not (train_ids & test_ids), "participant leakage train/test"
    assert not (val_ids & test_ids), "participant leakage validation/test"

    for name, mask in masks.items():
        if not mask.any():
            raise ValueError(f"partition {name!r} contains no windows")
    return masks


def partitions(windows):
    """Return (train, validation, test) WindowSet objects."""
    masks = split_masks(windows.subjects)
    return tuple(windows.subset(masks[name]) for name in ("train", "validation", "test"))


def arrays(windows, features: np.ndarray):
    """Split a feature matrix with the same subject-wise masks."""
    masks = split_masks(windows.subjects)
    return {name: (features[masks[name]], windows.labels[masks[name]])
            for name in ("train", "validation", "test")}


def describe(subjects) -> dict:
    """Compact summary of the split for logs and metadata files."""
    masks = split_masks(subjects)
    return {
        name: {
            "n_participants": len(SPLIT[name]),
            "participant_ids": SPLIT[name],
            "n_windows": int(mask.sum()),
        }
        for name, mask in masks.items()
    }


def write_split_file(path=SPLIT_PATH) -> dict:
    """Persist the frozen split to JSON (called by the bootstrap script)."""
    payload = {
        "description": (
            "Frozen subject-wise split inherited from the existing PT1 baseline "
            "(outputs/pt1_final_report.json). Participants are disjoint across "
            "train, validation and test."
        ),
        "n_participants": {name: len(ids) for name, ids in SPLIT.items()},
        **SPLIT,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False)
    return payload
