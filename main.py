"""
Entry point for centralized and federated segmentation training.

Dataset:
  EBHI-SEG – Enteroscope Biopsy Histopathological Image dataset for SEGmentation
  https://www.frontiersin.org/journals/medicine/articles/10.3389/fmed.2023.1114673/full
  https://figshare.com/articles/dataset/EBHI-SEG/21540159/1?file=38179080

  4,456 H&E-stained colorectal tissue patch images across 6 classes:
    Normal, Polyp, Serrated adenoma, Low-grade IN, High-grade IN, Adenocarcinoma

Usage:
  # Centralised training (all hospitals combined)
  python main.py --mode centralized

  # Federated simulation – non-IID, one class per hospital (6 hospitals)
  python main.py --mode federated

  # Federated simulation – IID, random partition into 4 hospitals
  python main.py --mode federated --partition random --n_clients 4

  # Override any config value on the command line
  python main.py --mode centralized --epochs 30 --batch_size 8

  # Use a custom config file
  python main.py --config configs/my_config.yaml --mode federated

IID = Independent and Identically Distributed
Each hospital/client has data that looks statistically the same — all classes, similar proportions. Like randomly shuffling a deck and dealing equal hands.

Non-IID = the opposite — each client's data has a different distribution. One hospital only sees colon polyps, another only sees adenocarcinomas, etc. This is realistic in medicine.
"""

from __future__ import annotations

import os
# Prevent OpenMP crash when multiple libraries (torch, albumentations/opencv) load duplicate runtimes on macOS
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
from pathlib import Path
from datetime import datetime
import sys
import logging

import yaml


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def setup_logging(output_dir: str, mode: str) -> Path:
    """Setup file logging for experiment output.
    
    Creates a timestamped log file in output_dir and configures logging
    to write all prints to both console and file.
    
    Args:
        output_dir: Directory where logs should be saved
        mode: 'centralized' or 'federated'
    
    Returns:
        Path to the log file
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Create timestamped log file
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = output_path / f'{mode}_{timestamp}.log'
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ],
        force=True  # Override any existing config
    )
    
    # Also redirect print() to logging (for convenience)
    class PrintToLog:
        def __init__(self, log_file):
            self.log_file = log_file
            self.terminal = sys.stdout
        
        def write(self, message):
            with open(self.log_file, 'a') as f:
                f.write(message)
            self.terminal.write(message)
        
        def flush(self):
            pass
    
    sys.stdout = PrintToLog(log_file)
    
    return log_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Centralized or federated pathology image segmentation/classification experiments."
    )
    parser.add_argument(
        "--config",
        default="configs/config.yaml",
        help="Path to the YAML config file (default: configs/config.yaml).",
    )
    parser.add_argument(
        "--mode",
        choices=["centralized", "federated"],
        default="centralized",
        help="Training mode (default: centralized).",
    )
    parser.add_argument(
        "--task",
        choices=["segmentation", "classification"],
        default=None,
        help="Task to train (default: segmentation).",
    )
    # Convenience overrides matching config.yaml keys
    parser.add_argument("--data_root", default=None)
    parser.add_argument("--validation_root", default=None, help="Optional external classification validation set root.")
    parser.add_argument("--classification_dataset", choices=["auto", "ebhi_seg", "nct_crc"], default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--image_size", type=int, default=None)
    parser.add_argument("--base_channels", type=int, default=None)
    parser.add_argument("--device", default=None, help="cpu | cuda | mps | auto")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--model_type",
        choices=["unet", "deeplab", "fcn", "resnet50", "densenet121"],
        default=None,
        help="Model architecture (default: unet). resnet50 and densenet121 are classification-only.",
    )
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=None, help="Use pre-trained weights for transfer learning.")
    parser.add_argument("--freeze_layers", choices=["none", "early", "backbone"], default=None, help="Layer freezing strategy (default: none).")
    # Federated-specific
    parser.add_argument("--fl_rounds", type=int, default=None)
    parser.add_argument("--local_epochs", type=int, default=None)
    parser.add_argument("--mu", type=float, default=None, help="FedProx proximal coefficient (default: 0.01).")
    parser.add_argument("--fl_algorithm", choices=["fedavg", "fedprox", "fedoptimizer"], default=None, help="Federated learning algorithm (default: fedavg).")
    parser.add_argument(
        "--partition",
        choices=["by_class", "random", "dirichlet"],
        default=None,
        dest="partition_strategy",
        help="Data partition strategy for federated mode (default: by_class).",
    )
    parser.add_argument("--n_clients", type=int, default=None)
    parser.add_argument("--dirichlet_alpha", type=float, default=None,
                        help="Dirichlet concentration for heterogeneous classification clients (smaller = more skewed).")
    parser.add_argument("--client_fraction", type=float, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Load base config
    config = load_config(args.config)

    # Apply CLI overrides (skip None values)
    overrides = {k: v for k, v in vars(args).items() if v is not None and k not in ("config", "mode")}
    config.update(overrides)

    if config.get("task", "segmentation") != "classification" and config.get("model_type") in {
        "resnet50", "densenet121"
    }:
        raise ValueError(
            f"Model '{config['model_type']}' requires --task classification."
        )

    # Setup logging BEFORE any prints
    log_file = setup_logging(config['output_dir'], args.mode)
    task = config.get("task", "segmentation")

    print(f"Task  : {task}")
    print(f"Mode  : {args.mode}")
    print(f"Config: {args.config}")
    print(f"Log   : {log_file}")
    for k, v in sorted(config.items()):
        print(f"  {k}: {v}")
    print()

    if task == "classification" and args.mode == "centralized":
        from src.classification_train import run_centralized_classification

        _, test_metrics = run_centralized_classification(config)
        print("\n=== Centralized Classification Complete ===")
        print(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
        print(f"Test Macro F1: {test_metrics['f1_macro']:.4f}")
        print(f"Test Loss    : {test_metrics['loss']:.4f}")
        print(f"Results saved to: {Path(config['output_dir']) / 'centralized_classification'}")
        print(f"Log saved to: {log_file}")

    elif task == "classification" and args.mode == "federated":
        from federated.classification_fl import run_federated_classification

        _, test_metrics = run_federated_classification(config)
        print("\n=== Federated Classification Complete ===")
        print(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
        print(f"Test Macro F1: {test_metrics['f1_macro']:.4f}")
        print(f"Test Loss    : {test_metrics['loss']:.4f}")
        print(f"Results saved to: {Path(config['output_dir']) / 'federated_classification'}")
        print(f"Log saved to: {log_file}")

    elif args.mode == "centralized":
        from src.train import run_centralized_training
        history, test_metrics = run_centralized_training(config)
        print("\n=== Centralized Training Complete ===")
        print(f"Test Dice : {test_metrics['dice']:.4f}")
        print(f"Test IoU  : {test_metrics['iou']:.4f}")
        print(f"Test Loss : {test_metrics['loss']:.4f}")
        print(f"Results saved to: {Path(config['output_dir']) / 'centralized'}")
        print(f"Log saved to: {log_file}")

    elif args.mode == "federated":
        from federated.fl_train import run_federated_training
        round_history, test_metrics = run_federated_training(config)
        print("\n=== Federated Training Complete ===")
        print(f"Test Dice : {test_metrics['dice']:.4f}")
        print(f"Test IoU  : {test_metrics['iou']:.4f}")
        print(f"Test Loss : {test_metrics['loss']:.4f}")
        print(f"Results saved to: {Path(config['output_dir']) / 'federated'}")
        print(f"Log saved to: {log_file}")


if __name__ == "__main__":
    main()
