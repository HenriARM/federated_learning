"""Classification architecture, initialization, and freezing regressions."""

import unittest
from unittest.mock import patch

import torch
from torchvision.models import DenseNet121_Weights, ResNet50_Weights

import main
from src import classification_model


class ClassificationModelTests(unittest.TestCase):
    def test_cli_accepts_pretrained_iid_models(self):
        for name in ("resnet50", "densenet121"):
            with self.subTest(model=name), patch("sys.argv", [
                "main.py", "--task", "classification", "--mode", "federated",
                "--model_type", name, "--pretrained", "--partition", "random",
            ]):
                args = main.parse_args()
                self.assertEqual(args.model_type, name)
                self.assertEqual(args.task, "classification")
                self.assertEqual(args.partition_strategy, "random")
                self.assertTrue(args.pretrained)

    def test_classification_models_rejected_for_segmentation(self):
        for name in ("resnet50", "densenet121"):
            with self.subTest(model=name), patch("sys.argv", [
                "main.py", "--model_type", name,
            ]), self.assertRaisesRegex(ValueError, "requires --task classification"):
                main.main()

    def test_pretrained_weights_and_six_class_output(self):
        for name, expected_weights in (
            ("resnet50", ResNet50_Weights.DEFAULT),
            ("densenet121", DenseNet121_Weights.DEFAULT),
            ("deeplab", ResNet50_Weights.DEFAULT),
            ("fcn", ResNet50_Weights.DEFAULT),
        ):
            with self.subTest(model=name):
                constructor_name = "densenet121" if name == "densenet121" else "resnet50"
                constructor = getattr(classification_model, constructor_name)
                # Exercise real architectures without downloading weights in tests.
                with patch.object(
                    classification_model,
                    constructor_name,
                    side_effect=lambda **kwargs: constructor(weights=None),
                ) as mocked:
                    model = classification_model.create_classification_model(name, 6)
                mocked.assert_called_once_with(weights=expected_weights)
                model.eval()
                with torch.no_grad():
                    self.assertEqual(model(torch.zeros(2, 3, 64, 64)).shape, (2, 6))

    def test_freezing_and_scratch_initialization(self):
        for name, head, early, late in (
            ("resnet50", "fc.", "layer2.", "layer3."),
            ("densenet121", "classifier.", "features.denseblock2.", "features.denseblock3."),
        ):
            for strategy in ("none", "early", "backbone", "head_only"):
                with self.subTest(model=name, strategy=strategy):
                    model = classification_model.create_classification_model(
                        name, 6, pretrained=False, freeze_layers=strategy
                    )
                    params = dict(model.named_parameters())
                    self.assertTrue(all(p.requires_grad for n, p in params.items() if n.startswith(head)))
                    if strategy == "none":
                        self.assertTrue(all(p.requires_grad for p in params.values()))
                    elif strategy == "early":
                        self.assertTrue(all(not p.requires_grad for n, p in params.items() if n.startswith(early)))
                        self.assertTrue(all(p.requires_grad for n, p in params.items() if n.startswith(late)))
                    else:
                        self.assertTrue(all(not p.requires_grad for n, p in params.items() if not n.startswith(head)))

    def test_invalid_freezing_is_rejected(self):
        for name in ("resnet50", "densenet121"):
            with self.subTest(model=name), self.assertRaisesRegex(ValueError, "Unknown freeze_layers"):
                classification_model.create_classification_model(
                    name, 6, pretrained=False, freeze_layers="invalid"
                )

    def test_legacy_small_cnn(self):
        model = classification_model.create_classification_model("unet", 6, pretrained=False)
        self.assertIsInstance(model, classification_model.ImageClassifier)
        with torch.no_grad():
            self.assertEqual(model(torch.zeros(2, 3, 64, 64)).shape, (2, 6))


if __name__ == "__main__":
    unittest.main()
