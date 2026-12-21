"""Scientific metric and report export regressions."""

import json
import tempfile
import unittest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset

from generate_classification_report import read_run_config
from src.classification_report import evaluate_classifier, plot_round_histories, save_test_report


class ClassificationReportTests(unittest.TestCase):
    def test_dataset_metrics_are_batch_size_invariant(self):
        targets = torch.tensor([0, 0, 0, 0, 1, 2, 2])
        logits = torch.tensor([
            [3., 0., 0.], [3., 0., 0.], [3., 0., 0.], [0., 3., 0.],
            [0., 3., 0.], [0., 0., 3.], [0., 3., 0.],
        ])
        dataset = TensorDataset(logits, targets)
        results = []
        for size in (2, 4, 7):
            metrics, actual, predictions = evaluate_classifier(
                torch.nn.Identity(), DataLoader(dataset, batch_size=size),
                torch.nn.CrossEntropyLoss(), torch.device("cpu"), ["A", "B", "C"],
            )
            self.assertEqual(actual, targets.tolist())
            self.assertAlmostEqual(metrics["accuracy"], 5 / 7)
            self.assertAlmostEqual(metrics["f1_macro"], f1_score(actual, predictions, average="macro"))
            self.assertAlmostEqual(metrics["loss"], torch.nn.functional.cross_entropy(logits, targets).item(), places=6)
            results.append(metrics)
        for key in results[0]:
            self.assertAlmostEqual(results[0][key], results[-1][key], places=6)

    def test_empty_evaluation_rejected(self):
        dataset = TensorDataset(torch.empty(0, 3), torch.empty(0, dtype=torch.long))
        with self.assertRaisesRegex(ValueError, "empty"):
            evaluate_classifier(
                torch.nn.Identity(), DataLoader(dataset), torch.nn.CrossEntropyLoss(),
                torch.device("cpu"), ["A", "B", "C"],
            )

    def test_confusion_counts_normalization_and_exports(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            save_test_report(
                [0, 0, 1], [0, 1, 1], ["A", "B", "C"],
                {"loss": 0.5, "accuracy": 2 / 3, "f1_macro": 4 / 9}, path, {"test": True},
            )
            report = json.loads((path / "test_metrics.json").read_text())
            np.testing.assert_array_equal(report["confusion_matrix"], [[1, 1, 0], [0, 1, 0], [0, 0, 0]])
            self.assertEqual(report["classification_report"]["A"]["support"], 2)
            self.assertEqual(report["classification_report"]["C"]["support"], 0)
            self.assertEqual(len(list(path.glob("*.pdf"))), 3)
            self.assertEqual(len(list(path.glob("*.png"))), 3)
            self.assertEqual(len(list(path.glob("*.csv"))), 2)

    def test_config_recovered_only_from_header_and_ambiguity_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            config = {
                "model_type": "resnet50", "data_root": "data/EBHI-SEG", "seed": 42,
                "val_ratio": 0.15, "test_ratio": 0.15, "image_size": 224, "batch_size": 16,
            }
            text = "Task: classification\n" + "\n".join(f"  {key}: {value}" for key, value in config.items())
            (path / "federated_1.log").write_text(text + "\n\n  client_0: n=261\n")
            self.assertEqual(read_run_config(path), config)
            (path / "federated_2.log").write_text(text)
            with self.assertRaisesRegex(ValueError, "Expected one"):
                read_run_config(path)

    def test_legacy_and_new_curve_exports(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            row = {"round": 1, "loss": 0.5, "accuracy": 0.8, "f1_macro": 0.7}
            plot_round_histories({"old": {"rounds": [row]}}, path / "old")
            plot_round_histories({
                "new": {"rounds": [{**row, "train_loss": 0.6}], "metric_aggregation": "dataset"}
            }, path / "new")
            for folder in ("old", "new"):
                self.assertTrue((path / folder / "round_curves.pdf").is_file())


if __name__ == "__main__":
    unittest.main()
