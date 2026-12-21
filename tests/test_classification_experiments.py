"""Regression tests for experiment dispatch and client distribution reports."""

import contextlib
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch.nn as nn
from matplotlib.axes import Axes
from PIL import Image

import run_classification_experiments as experiments
from federated.classification_fl import (
    _report_client_distributions,
    run_federated_classification,
)
from src.classification_dataset import EBHISEGClassificationDataset
from src.dataset import CLASSES


class ExperimentRunnerTests(unittest.TestCase):
    def test_four_pretrained_iid_runs_have_unique_outputs_and_shared_settings(self):
        with patch("sys.argv", [
            "run_classification_experiments.py", "--fl_rounds", "2", "--mu", "0.05",
        ]), patch.object(experiments.subprocess, "run") as run, contextlib.redirect_stdout(io.StringIO()):
            experiments.main()
        self.assertEqual(run.call_count, 4)
        combinations = set()
        outputs = set()
        for call in run.call_args_list:
            command = call.args[0]
            value = lambda key: command[command.index(key) + 1]
            combinations.add((value("--model_type"), value("--fl_algorithm")))
            outputs.add(value("--output_dir"))
            self.assertEqual(value("--task"), "classification")
            self.assertEqual(value("--partition"), "random")
            self.assertEqual(value("--freeze_layers"), "none")
            self.assertEqual(value("--seed"), "42")
            self.assertEqual(value("--n_clients"), "6")
            self.assertEqual(value("--client_fraction"), "1.0")
            self.assertEqual(value("--fl_rounds"), "2")
            self.assertEqual(value("--mu"), "0.05")
            self.assertIn("--pretrained", command)
            self.assertTrue(call.kwargs["check"])
        self.assertEqual(combinations, {
            ("resnet50", "fedavg"), ("resnet50", "fedprox"),
            ("densenet121", "fedavg"), ("densenet121", "fedprox"),
        })
        self.assertEqual(len(outputs), 4)

    def test_failed_run_stops_matrix(self):
        with patch("sys.argv", ["run_classification_experiments.py"]), patch.object(
            experiments.subprocess, "run",
            side_effect=subprocess.CalledProcessError(1, ["main.py"]),
        ) as run, contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(subprocess.CalledProcessError):
                experiments.main()
        self.assertEqual(run.call_count, 1)


class DistributionTests(unittest.TestCase):
    def test_exact_counts_percentages_and_stacked_bars(self):
        clients = {
            "client_0": EBHISEGClassificationDataset(samples=[("a", 0), ("b", 0), ("c", 1)]),
            "client_1": EBHISEGClassificationDataset(samples=[("d", 1)]),
        }
        output = io.StringIO()
        figures_before = plt.get_fignums()
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(output):
            path = Path(directory)
            with patch("matplotlib.axes.Axes.bar", autospec=True, side_effect=Axes.bar) as bar:
                _report_client_distributions(clients, path)
            self.assertEqual(bar.call_count, len(CLASSES))
            np.testing.assert_allclose(bar.call_args_list[0].args[2], [200 / 3, 0])
            np.testing.assert_allclose(bar.call_args_list[1].args[2], [100 / 3, 100])
            np.testing.assert_allclose(bar.call_args_list[1].kwargs["bottom"], [200 / 3, 0])
            report = json.loads((path / "client_distribution.json").read_text())
            self.assertEqual(report["total_samples"], 4)
            first = report["clients"]["client_0"]
            self.assertEqual(first["n_samples"], 3)
            self.assertEqual(first["training_share"], 0.75)
            self.assertEqual(first["class_counts"][CLASSES[0]], 2)
            self.assertEqual(first["class_proportions"][CLASSES[0]], 2 / 3)
            for client in report["clients"].values():
                self.assertEqual(len(client["class_counts"]), len(CLASSES))
                self.assertAlmostEqual(sum(client["class_proportions"].values()), 1)
                self.assertEqual(client["class_counts"][CLASSES[-1]], 0)
            self.assertTrue((path / "client_distribution.png").is_file())
        self.assertIn("client_0: n=3, 75.00%", output.getvalue())
        self.assertIn("66.67%", output.getvalue())
        self.assertEqual(plt.get_fignums(), figures_before)

    def test_empty_clients_are_rejected(self):
        for clients in ({}, {"empty": EBHISEGClassificationDataset(samples=[])}):
            with self.subTest(clients=clients), tempfile.TemporaryDirectory() as directory:
                with self.assertRaisesRegex(ValueError, "nonempty"):
                    _report_client_distributions(clients, Path(directory))

    def test_each_algorithm_saves_report_and_trains_one_round(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_root = root / "data"
            for label in CLASSES:
                image_dir = data_root / label / "image"
                image_dir.mkdir(parents=True)
                for index in range(10):
                    Image.new("RGB", (8, 8), color=(index * 20, 90, 120)).save(image_dir / f"{index}.png")
            reports = []
            for algorithm in ("fedavg", "fedprox"):
                config = {
                    "data_root": str(data_root), "output_dir": str(root / algorithm),
                    "partition_strategy": "random", "n_clients": 3, "seed": 42,
                    "device": "cpu", "image_size": 32, "batch_size": 8,
                    "fl_rounds": 1, "local_epochs": 1, "fl_algorithm": algorithm,
                }
                with patch(
                    "federated.classification_fl.create_classification_model",
                    side_effect=lambda *args, **kwargs: nn.Sequential(
                        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, len(CLASSES))
                    ),
                ), contextlib.redirect_stdout(io.StringIO()):
                    history, metrics = run_federated_classification(config)
                output_dir = root / algorithm / "federated_classification"
                self.assertEqual(len(history), 1)
                self.assertGreaterEqual(history[0]["train_loss"], 0)
                self.assertIn("accuracy", metrics)
                self.assertTrue((output_dir / "best_model.pt").is_file())
                self.assertTrue((output_dir / "fl_history.json").is_file())
                saved_history = json.loads((output_dir / "fl_history.json").read_text())
                self.assertEqual(saved_history["metric_aggregation"], "dataset")
                self.assertEqual(json.loads((output_dir / "run_config.json").read_text()), config)
                for name in ("round_curves", "confusion_matrix", "confusion_matrix_normalized", "per_class_scores"):
                    for extension in ("png", "pdf"):
                        self.assertTrue((output_dir / "figures" / f"{name}.{extension}").is_file())
                with Image.open(output_dir / "client_distribution.png") as image:
                    image.verify()
                report = json.loads((output_dir / "client_distribution.json").read_text())
                self.assertEqual(report["total_samples"], 48)
                self.assertEqual([client["n_samples"] for client in report["clients"].values()], [16] * 3)
                reports.append(report)
            self.assertEqual(reports[0], reports[1])


if __name__ == "__main__":
    unittest.main()
