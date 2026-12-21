"""Dataset-level classification evaluation and publication figure exports."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix

from src.utils import save_history


def evaluate_classifier(model, loader, criterion, device, class_names):
    """Compute metrics across all samples, not by averaging batch metrics."""
    model.eval()
    targets_all, predictions_all = [], []
    loss_sum = 0.0
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device, dtype=torch.long)
            logits = model(images)
            loss_sum += criterion(logits, targets).item() * len(targets)
            targets_all.extend(targets.cpu().tolist())
            predictions_all.extend(logits.argmax(dim=1).cpu().tolist())
    if not targets_all:
        raise ValueError("Cannot evaluate an empty classification dataset.")
    report = classification_report(
        targets_all, predictions_all, labels=list(range(len(class_names))),
        target_names=class_names, output_dict=True, zero_division=0,
    )
    metrics = {
        "loss": loss_sum / len(targets_all),
        "accuracy": float(np.mean(np.asarray(targets_all) == predictions_all)),
        "f1_macro": report["macro avg"]["f1-score"],
    }
    return metrics, targets_all, predictions_all


def _save_figure(fig, path: Path) -> None:
    try:
        fig.tight_layout()
        for extension in ("png", "pdf"):
            fig.savefig(path.with_suffix(f".{extension}"), dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)


def plot_round_histories(histories: dict[str, dict], output_dir: Path) -> None:
    """Compare saved validation curves, preserving legacy metric semantics."""
    output_dir.mkdir(parents=True, exist_ok=True)
    legacy = any(history.get("metric_aggregation") != "dataset" for history in histories.values())
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for name, history in histories.items():
        rounds = history["rounds"]
        x = [row["round"] for row in rounds]
        for ax, key, title in zip(
            axes, ("loss", "accuracy", "f1_macro"),
            ("Validation cross-entropy", "Validation accuracy", "Validation macro-F1"),
        ):
            line, = ax.plot(x, [row[key] for row in rounds], label=name, linewidth=1.6)
            if key == "loss" and all("train_loss" in row for row in rounds):
                ax.plot(x, [row["train_loss"] for row in rounds], linestyle="--",
                        color=line.get_color(), label=f"{name} local training CE")
            ax.set_xlabel("Communication round")
            ax.set_ylabel(title)
            ax.grid(alpha=0.25)
    for ax in axes:
        ax.legend(fontsize=7)
    if legacy:
        fig.suptitle("Historical curves: validation metrics are unweighted batch averages")
    _save_figure(fig, output_dir / "round_curves")


def save_test_report(
    targets, predictions, class_names, metrics: dict, output_dir: Path, metadata: dict
) -> dict:
    """Export confusion matrices, per-class scores, and exact underlying values."""
    output_dir.mkdir(parents=True, exist_ok=True)
    labels = list(range(len(class_names)))
    matrix = confusion_matrix(targets, predictions, labels=labels)
    per_class = classification_report(
        targets, predictions, labels=labels, target_names=class_names,
        output_dict=True, zero_division=0,
    )
    save_history({
        "metrics": metrics, "classification_report": per_class,
        "confusion_matrix": matrix.tolist(), "class_names": class_names,
        "metadata": metadata,
    }, output_dir / "test_metrics.json")
    with (output_dir / "per_class_metrics.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["class", "precision", "recall", "f1", "support"])
        for label in class_names:
            row = per_class[label]
            writer.writerow([label, row["precision"], row["recall"], row["f1-score"], row["support"]])
    with (output_dir / "confusion_matrix.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["true / predicted", *class_names])
        for label, row in zip(class_names, matrix):
            writer.writerow([label, *row.tolist()])
    totals = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, totals, out=np.zeros_like(matrix, dtype=float), where=totals != 0)
    for name, values, title in (
        ("confusion_matrix", matrix, "Test confusion matrix (counts)"),
        ("confusion_matrix_normalized", normalized, "Test confusion matrix (row-normalized)"),
    ):
        fig, ax = plt.subplots(figsize=(9, 8))
        image = ax.imshow(values, cmap="Blues", vmin=0, vmax=1 if name.endswith("normalized") else None)
        fig.colorbar(image, ax=ax)
        ax.set_xticks(labels, class_names, rotation=45, ha="right")
        ax.set_yticks(labels, class_names)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.set_title(title)
        threshold = values.max() / 2
        for row in labels:
            for column in labels:
                text = f"{values[row, column]:.1%}" if name.endswith("normalized") else str(values[row, column])
                ax.text(column, row, text, ha="center", va="center",
                        color="white" if values[row, column] > threshold else "black")
        _save_figure(fig, output_dir / name)
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(class_names))
    for offset, key, label in (
        (-0.25, "precision", "Precision"), (0, "recall", "Recall"), (0.25, "f1-score", "F1"),
    ):
        ax.bar(x + offset, [per_class[name][key] for name in class_names], width=0.25, label=label)
    ax.set_xticks(x, class_names, rotation=35, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Test score")
    ax.legend()
    _save_figure(fig, output_dir / "per_class_scores")
    return per_class


def plot_test_comparison(results: dict[str, dict], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "test_comparison.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["experiment", "loss", "accuracy", "macro_f1"])
        for name, metrics in results.items():
            writer.writerow([name, metrics["loss"], metrics["accuracy"], metrics["f1_macro"]])
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, key, title in zip(
        axes, ("loss", "accuracy", "f1_macro"),
        ("Test cross-entropy", "Test accuracy", "Test macro-F1"),
    ):
        ax.bar(list(results), [metrics[key] for metrics in results.values()])
        ax.tick_params(axis="x", rotation=45)
        ax.set_ylabel(title)
        if key != "loss":
            ax.set_ylim(0, 1.05)
    _save_figure(fig, output_dir / "test_comparison")
