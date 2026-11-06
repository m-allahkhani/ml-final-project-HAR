"""Plot helpers shared by the notebooks and the experiment scripts."""

from __future__ import annotations

import numpy as np

from .config import CLASS_ORDER, FIGURES_DIR, SAMPLING_RATE_HZ


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def save(fig, name: str):
    path = FIGURES_DIR / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt = _plt()
    plt.close(fig)
    return path


def class_distribution(counts: dict, name: str = "class_distribution"):
    plt = _plt()
    classes = list(counts)
    values = [counts[c] for c in classes]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    bars = ax.bar(classes, values, color="#3b6ea5")
    ax.bar_label(bars, fmt="%d", fontsize=8)
    ax.set_ylabel("windows")
    ax.set_title("Window count per activity")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.3)
    return save(fig, name)


def subject_activity_heatmap(table: np.ndarray, subjects, name="subject_activity_heatmap"):
    """table: (n_subjects, n_classes) window counts."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.5, 8.0))
    image = ax.imshow(np.log1p(table), aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(CLASS_ORDER)))
    ax.set_xticklabels(CLASS_ORDER, rotation=40, ha="right")
    ax.set_yticks(range(len(subjects)))
    ax.set_yticklabels(subjects, fontsize=7)
    ax.set_xlabel("activity")
    ax.set_ylabel("participant id")
    ax.set_title("log(1 + window count) per participant and activity")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    return save(fig, name)


def signal_examples(windows, labels, examples_per_class: int = 1, name="signal_examples"):
    plt = _plt()
    fig, axes = plt.subplots(len(CLASS_ORDER), 1, figsize=(8, 1.35 * len(CLASS_ORDER)),
                             sharex=True)
    axes = np.atleast_1d(axes)
    for axis, class_index in zip(axes, range(len(CLASS_ORDER))):
        candidates = np.flatnonzero(labels == class_index)
        if candidates.size == 0:
            continue
        window = windows[candidates[0]]
        time_axis = np.arange(len(window)) / SAMPLING_RATE_HZ
        for channel, color in enumerate(["#1f77b4", "#d62728", "#2ca02c"]):
            axis.plot(time_axis, window[:, channel], color=color, linewidth=0.9,
                      label="xyz"[channel])
        axis.set_ylabel(CLASS_ORDER[class_index], fontsize=8, rotation=0,
                        ha="right", va="center")
        axis.grid(alpha=0.3)
    axes[0].legend(ncol=3, fontsize=7, loc="upper right")
    axes[-1].set_xlabel("time (s)")
    fig.suptitle("Example accelerometer windows", fontsize=10)
    return save(fig, name)


def feature_histograms(X, labels, feature_names, features=("x_mean", "x_std"), name="feature_histograms"):
    plt = _plt()
    selected = [feature_names.index(f) for f in features if f in feature_names]
    fig, axes = plt.subplots(1, len(selected), figsize=(4.3 * len(selected), 3.2))
    axes = np.atleast_1d(axes)
    for axis, index in zip(axes, selected):
        for class_index, activity in enumerate(CLASS_ORDER):
            values = X[labels == class_index, index]
            axis.hist(values, bins=45, density=True, alpha=0.45, label=activity)
        axis.set_title(feature_names[index])
        axis.set_ylabel("density")
        axis.grid(alpha=0.3)
    axes[0].legend(fontsize=6)
    return save(fig, name)


def correlation_heatmap(corr: np.ndarray, names, name="feature_correlation", max_features=33):
    plt = _plt()
    subset = min(max_features, corr.shape[0])
    fig, ax = plt.subplots(figsize=(8.6, 7.2))
    image = ax.imshow(corr[:subset, :subset], cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(subset))
    ax.set_yticks(range(subset))
    ax.set_xticklabels(names[:subset], rotation=90, fontsize=5.5)
    ax.set_yticklabels(names[:subset], fontsize=5.5)
    ax.set_title("Feature correlation matrix (train partition)")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    return save(fig, name)


def explained_variance(ratios: np.ndarray, cumulative: np.ndarray,
                       name="pca_explained_variance"):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 3.8))
    components = np.arange(1, len(ratios) + 1)
    ax.bar(components, ratios, color="#4c72b0", label="individual")
    ax.plot(components, cumulative, "o-", color="#c44e52", markersize=3,
            label="cumulative")
    ax.set_xlabel("principal component")
    ax.set_ylabel("explained variance ratio")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_title("PCA explained variance")
    return save(fig, name)


def pca_scatter(scores, labels, title="PCA projection of activity windows",
                name="pca_scatter"):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    for class_index, activity in enumerate(CLASS_ORDER):
        mask = labels == class_index
        ax.scatter(scores[mask, 0], scores[mask, 1], s=6, alpha=0.35, label=activity)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(title)
    ax.legend(markerscale=2, fontsize=7)
    ax.grid(alpha=0.3)
    return save(fig, name)


def convergence_curve(histories: dict, name="em_convergence",
                      title="EM log-likelihood per iteration"):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    for label, history in histories.items():
        ax.plot(np.arange(1, len(history) + 1), history, label=str(label))
    ax.set_xlabel("iteration")
    ax.set_ylabel("log-likelihood")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    return save(fig, name)


def sequence_plot(true_states, predicted_states, title, name):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(9, 2.8))
    steps = np.arange(len(true_states))
    ax.step(steps, true_states, where="mid", label="true", linewidth=1.6)
    ax.step(steps, predicted_states, where="mid", label="decoded",
            linewidth=1.2, linestyle="--")
    ax.set_yticks(range(len(CLASS_ORDER)))
    ax.set_yticklabels(CLASS_ORDER, fontsize=7)
    ax.set_xlabel("window index in sequence")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="upper right")
    return save(fig, name)


def transition_matrix_heatmap(matrix: np.ndarray, name="transition_matrix"):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(CLASS_ORDER)))
    ax.set_yticks(range(len(CLASS_ORDER)))
    ax.set_xticklabels(CLASS_ORDER, rotation=40, ha="right")
    ax.set_yticklabels(CLASS_ORDER)
    ax.set_xlabel("next activity")
    ax.set_ylabel("current activity")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if matrix[i, j] > 0.5 else "black")
    ax.set_title("Estimated transition matrix (training sequences)")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    return save(fig, name)


def training_curve(history: dict, name="cnn_training"):
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["val_loss"], label="validation")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("cross-entropy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].plot(epochs, history["val_accuracy"], color="#2ca02c")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("validation accuracy")
    axes[1].grid(alpha=0.3)
    fig.suptitle("1D-CNN training", fontsize=10)
    return save(fig, name)
