"""Run the pretrained IID classification model/algorithm experiment matrix."""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=["resnet50", "densenet121"],
                        default=["resnet50", "densenet121"])
    parser.add_argument("--algorithms", nargs="+", choices=["fedavg", "fedprox"],
                        default=["fedavg", "fedprox"])
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--output_dir", default="outputs/classification_iid")
    parser.add_argument("--data_root", default=None)
    parser.add_argument("--n_clients", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fl_rounds", type=int, default=None)
    parser.add_argument("--local_epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--mu", type=float, default=None)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    shared_args = [
        "--config", args.config, "--task", "classification", "--mode", "federated",
        "--partition", "random", "--pretrained", "--freeze_layers", "none",
        "--client_fraction", "1.0", "--n_clients", str(args.n_clients),
        "--seed", str(args.seed),
    ]
    for key in (
        "data_root", "fl_rounds", "local_epochs", "batch_size",
        "learning_rate", "mu", "device",
    ):
        value = getattr(args, key)
        if value is not None:
            shared_args.extend([f"--{key}", str(value)])

    for model in args.models:
        for algorithm in args.algorithms:
            output_dir = Path(args.output_dir) / f"{model}_{algorithm}"
            command = [
                sys.executable, "-u", str(Path(__file__).with_name("main.py")),
                *shared_args, "--model_type", model, "--fl_algorithm", algorithm,
                "--output_dir", str(output_dir),
            ]
            print(f"\n=== IID classification: {model} / {algorithm} ===", flush=True)
            print(shlex.join(command), flush=True)
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
