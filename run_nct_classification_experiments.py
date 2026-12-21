"""Run NCT-CRC-HE federated classification model/algorithm experiments."""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=["resnet50", "densenet121", "unet"],
                        default=["resnet50", "densenet121"])
    parser.add_argument("--algorithms", nargs="+", choices=["fedavg", "fedprox", "fedoptimizer"],
                        default=["fedavg", "fedprox", "fedoptimizer"])
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--data_root", default="data/NCT-CRC-HE-100K")
    parser.add_argument("--validation_root", default="data/CRC-VAL-HE-7K")
    parser.add_argument("--output_dir", default="outputs/nct_crc")
    parser.add_argument("--n_clients", type=int, default=6)
    parser.add_argument("--dirichlet_alpha", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fl_rounds", type=int, default=None)
    parser.add_argument("--local_epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--server_learning_rate", type=float, default=None)
    parser.add_argument("--mu", type=float, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--freeze_layers", choices=["none", "early", "backbone"], default="none")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    shared_args = [
        "--config", args.config, "--task", "classification", "--mode", "federated",
        "--classification_dataset", "nct_crc", "--data_root", args.data_root,
        "--partition", "dirichlet", "--n_clients", str(args.n_clients),
        "--dirichlet_alpha", str(args.dirichlet_alpha), "--seed", str(args.seed),
        "--client_fraction", "1.0", "--freeze_layers", args.freeze_layers,
    ]
    if args.validation_root:
        shared_args.extend(["--validation_root", args.validation_root])
    shared_args.append("--pretrained" if args.pretrained else "--no-pretrained")
    for key in (
        "fl_rounds", "local_epochs", "batch_size", "learning_rate",
        "server_learning_rate", "mu", "device",
    ):
        value = getattr(args, key)
        if value is not None:
            shared_args.extend([f"--{key}", str(value)])

    alpha_label = f"alpha_{args.dirichlet_alpha:g}"
    for model in args.models:
        for algorithm in args.algorithms:
            output_dir = Path(args.output_dir) / alpha_label / f"{model}_{algorithm}"
            command = [
                sys.executable, "-u", str(Path(__file__).with_name("main.py")),
                *shared_args, "--model_type", model, "--fl_algorithm", algorithm,
                "--output_dir", str(output_dir),
            ]
            print(f"\n=== NCT-CRC-HE: {model} / {algorithm} / alpha={args.dirichlet_alpha:g} ===", flush=True)
            print(shlex.join(command), flush=True)
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
