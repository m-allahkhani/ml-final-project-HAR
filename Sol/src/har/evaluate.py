"""Evaluation protocol and result persistence.

Every stage uses these helpers so that accuracy, macro-F1, per-class reports
and confusion matrices are computed identically.  Test data is only ever
passed to ``evaluate`` for the final number of a stage; model selection
always uses the validation partition.
"""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)

from .config import CLASS_ORDER, FIGURES_DIR, METRICS_DIR, TABLES_DIR


def metrics(y_true, y_pred, class_order=None) -> dict:
    class_order = class_order or CLASS_ORDER
    labels = list(range(len(class_order)))
    report = classification_report(
        y_true, y_pred, labels=labels, target_names=class_order,
        output_dict=True, zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted")),
        "per_class": {
            name: {
                "precision": float(report[name]["precision"]),
                "recall": float(report[name]["recall"]),
                "f1": float(report[name]["f1-score"]),
                "support": int(report[name]["support"]),
            }
            for name in class_order
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "class_order": class_order,
        "n_samples": int(len(y_true)),
    }


def summary_line(name: str, result: dict) -> str:
    return (f"{name:<34s} acc={result['accuracy']:.4f}  "
            f"macroF1={result['macro_f1']:.4f}  n={result['n_samples']}")


@contextmanager
def timer():
    """Measure wall-clock time of a block in seconds."""
    started = time.perf_counter()
    box = {}
    try:
        yield box
    finally:
        box["seconds"] = time.perf_counter() - started


def save_json(payload, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def _default(value):
        if isinstance(value, (np.floating, np.integer)):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(f"not JSON serialisable: {type(value)}")

    with path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False, default=_default)
    return path


def load_json(path: Path):
    with Path(path).open("r", encoding="utf-8") as stream:
        return json.load(stream)


def save_table(rows: list[dict], name: str) -> Path:
    import pandas as pd

    path = TABLES_DIR / f"{name}.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def metrics_path(stage: str) -> Path:
    return METRICS_DIR / f"{stage}_metrics.json"


def figure_path(name: str) -> Path:
    return FIGURES_DIR / f"{name}.png"


def plot_confusion(result: dict, title: str, name: str, normalize: bool = False):
    """Save a confusion-matrix figure and return its path."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matrix = np.asarray(result["confusion_matrix"], dtype=float)
    if normalize:
        row_sums = matrix.sum(axis=1, keepdims=True)
        matrix = np.divide(matrix, np.where(row_sums == 0, 1, row_sums))

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(result["class_order"])))
    ax.set_yticks(range(len(result["class_order"])))
    ax.set_xticklabels(result["class_order"], rotation=40, ha="right")
    ax.set_yticklabels(result["class_order"])
    ax.set_xlabel("Predicted activity")
    ax.set_ylabel("True activity")
    ax.set_title(title)
    threshold = matrix.max() / 2 if matrix.size else 0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            text = f"{value:.2f}" if normalize else f"{int(value)}"
            ax.text(j, i, text, ha="center", va="center", fontsize=8,
                    color="white" if value > threshold else "black")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    path = figure_path(name)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def plot_per_class(result: dict, title: str, name: str):
    """Bar chart of per-class precision / recall / F1."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    classes = result["class_order"]
    precision = [result["per_class"][c]["precision"] for c in classes]
    recall = [result["per_class"][c]["recall"] for c in classes]
    f1 = [result["per_class"][c]["f1"] for c in classes]

    positions = np.arange(len(classes))
    width = 0.27
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    ax.bar(positions - width, precision, width, label="precision")
    ax.bar(positions, recall, width, label="recall")
    ax.bar(positions + width, f1, width, label="F1")
    ax.set_xticks(positions)
    ax.set_xticklabels(classes, rotation=25, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    path = figure_path(name)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path
