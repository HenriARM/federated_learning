"""Re-evaluate completed EBHI FL checkpoints and export PNG/PDF figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import torch
import yaml
from torch.utils.data import DataLoader

from src.classification_dataset import build_classification_datasets
from src.classification_model import create_classification_model
from src.classification_report import (
    evaluate_classifier,
    plot_round_histories,
    plot_test_comparison,
    save_test_report,
)
from src.utils import get_device, load_checkpoint, save_history


def read_run_config(run_dir: Path) -> dict:
    saved = run_dir / "federated_classification" / "run_config.json"
    if saved.exists():
        return json.loads(saved.read_text())
    logs = sorted(run_dir.glob("federated_*.log"))
    if len(logs) != 1:
        raise ValueError(f"Expected one historical run log in {run_dir}, found {len(logs)}.")
    lines = logs[0].read_text().splitlines()
    config_lines = []
    for line in lines:
        if line.startswith("  ") and not line.startswith("    "):
            config_lines.append(line[2:])
        elif config_lines:
            break
    config = yaml.safe_load("\n".join(config_lines))
    required = {"model_type", "data_root", "seed", "val_ratio", "test_ratio", "image_size", "batch_size"}
    if not isinstance(config, dict) or not required.issubset(config):
        raise ValueError(f"Cannot recover complete run configuration from {logs[0]}.")
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs_dir", type=Path, default=Path("outputs/classification_iid"))
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    output_dir = args.output_dir or args.runs_dir / "paper_figures"
    device = get_device(args.device)
    histories, results = {}, {}
    run_dirs = sorted(path.parent.parent for path in args.runs_dir.glob("**/federated_classification/fl_history.json"))
    if not run_dirs:
        raise ValueError(f"No completed FL histories found under {args.runs_dir}.")
    for run_dir in run_dirs:
        run_label = "_".join(run_dir.relative_to(args.runs_dir).parts)
        config = read_run_config(run_dir)
        saved_dir = run_dir / "federated_classification"
        history = json.loads((saved_dir / "fl_history.json").read_text())
        histories[run_label] = history
        _, val_ds, test_ds = build_classification_datasets(
            config["data_root"], image_size=config["image_size"],
            val_ratio=config["val_ratio"], test_ratio=config["test_ratio"], seed=config["seed"],
            dataset_name=config.get("classification_dataset", "auto"),
            validation_root=config.get("validation_root"),
        )
        class_names = val_ds.class_names
        model = create_classification_model(
            config["model_type"], len(class_names),
            base_channels=config.get("base_channels", 32), pretrained=False,
        ).to(device)
        checkpoint_round, _ = load_checkpoint(saved_dir / "best_model.pt", model)
        loader = DataLoader(test_ds, batch_size=config["batch_size"], shuffle=False)
        metrics, targets, predictions = evaluate_classifier(
            model, loader, torch.nn.CrossEntropyLoss(), device, class_names
        )
        per_run = output_dir / run_label
        save_test_report(targets, predictions, class_names, metrics, per_run, {
            "checkpoint": str(saved_dir / "best_model.pt"), "checkpoint_round": checkpoint_round,
            "config": config, "test_samples": len(test_ds), "validation_samples": len(val_ds),
            "split": "Class-stratified image-level test split from training root; patient independence not verified",
            "validation_source": config.get("validation_root", "held-out split from training root"),
            "checkpoint_selection": (
                "dataset-level validation macro-F1" if history.get("metric_aggregation") == "dataset"
                else "legacy batch-averaged validation macro-F1"
            ),
        })
        save_history({"samples": [
            {"image": sample[0], "true_class": target, "predicted_class": prediction}
            for sample, target, prediction in zip(test_ds.samples, targets, predictions)
        ]}, per_run / "test_predictions.json")
        plot_round_histories({run_label: history}, per_run)
        results[run_label] = metrics
        print(f"{run_label}: checkpoint round {checkpoint_round}, test n={len(test_ds)}, {metrics}", flush=True)
        if not all("train_loss" in row for row in history["rounds"]):
            print("  Historical training loss unavailable; no training curve fabricated.", flush=True)
    plot_round_histories(histories, output_dir)
    plot_test_comparison(results, output_dir)
    print(f"Reports saved to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
