"""
Visualization Utilities
Generates publication-quality charts for confusion matrices, ROC curves,
training loss/accuracy history, and LIME/SHAP feature attributions.
"""

from pathlib import Path
from typing import List, Dict, Any, Optional
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend safe for headless servers and APIs
import matplotlib.pyplot as plt
import numpy as np


def plot_confusion_matrix(
    cm: List[List[int]],
    class_names: List[str],
    title: str,
    output_path: Path,
    normalize: bool = False,
):
    """Plots and saves a formatted confusion matrix heatmap."""
    cm_arr = np.array(cm, dtype=float)
    if normalize:
        row_sums = cm_arr.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        cm_arr = cm_arr / row_sums

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm_arr, interpolation="nearest", cmap="Blues")
    fig.colorbar(im)

    tick_marks = np.arange(len(class_names))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=10)
    ax.set_yticklabels(class_names, fontsize=10)

    fmt = ".2f" if normalize else "d"
    thresh = cm_arr.max() / 2.0
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            val = format(cm_arr[i, j], fmt) if normalize else int(cm_arr[i, j])
            ax.text(
                j, i, str(val),
                horizontalalignment="center",
                color="white" if cm_arr[i, j] > thresh else "black",
                fontsize=10,
                fontweight="bold"
            )

    ax.set_ylabel("True Label", fontsize=11, fontweight="bold")
    ax.set_xlabel("Predicted Label", fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_training_history(
    history: Dict[str, List[float]],
    output_path: Path,
):
    """Plots multi-task training and validation loss & accuracy curves."""
    epochs = range(1, len(history.get("train_loss", [])) + 1)
    if not epochs:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss subplot
    axes[0].plot(epochs, history.get("train_loss", []), "o-", label="Train Total Loss", color="#1f77b4", lw=2)
    axes[0].plot(epochs, history.get("val_loss", []), "s--", label="Val Total Loss", color="#ff7f0e", lw=2)
    if "val_emotion_loss" in history:
        axes[0].plot(epochs, history["val_emotion_loss"], ":", label="Val Emotion Loss", color="#2ca02c")
    if "val_offensive_loss" in history:
        axes[0].plot(epochs, history["val_offensive_loss"], ":", label="Val Offensive Loss", color="#d62728")
    axes[0].set_title("Training and Validation Loss", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch", fontsize=10)
    axes[0].set_ylabel("Loss", fontsize=10)
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend()

    # Accuracy / F1 subplot
    if "val_emotion_macro_f1" in history:
        axes[1].plot(epochs, history["val_emotion_macro_f1"], "o-", label="Val Emotion Macro F1", color="#2ca02c", lw=2)
    if "val_offensive_f1" in history:
        axes[1].plot(epochs, history["val_offensive_f1"], "s-", label="Val Offensive F1", color="#d62728", lw=2)
    axes[1].set_title("Validation Metric Progression", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch", fontsize=10)
    axes[1].set_ylabel("F1 Score", fontsize=10)
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend()

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_attribution_bar(
    tokens: List[str],
    weights: List[float],
    title: str,
    output_path: Path,
):
    """
    Renders horizontal bar chart for LIME or SHAP token contributions.
    Positive attributions are highlighted in green/blue, negative in red.
    """
    if not tokens or not weights:
        return

    y_pos = np.arange(len(tokens))
    colors = ["#2ecc71" if w >= 0 else "#e74c3c" for w in weights]

    fig, ax = plt.subplots(figsize=(8, max(4, len(tokens) * 0.4)))
    ax.barh(y_pos, weights, color=colors, align="center", edgecolor="black", linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(tokens, fontsize=10)
    ax.invert_yaxis()  # top-down ranking
    ax.axvline(x=0, color="gray", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Attribution Weight (Contribution to Prediction)", fontsize=10, fontweight="bold")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
