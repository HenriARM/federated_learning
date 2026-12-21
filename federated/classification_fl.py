"""Federated learning pipeline for EBHI-SEG image classification."""

from __future__ import annotations

import copy
import random
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.classification_dataset import (
    EBHISEGClassificationDataset,
    build_classification_datasets,
)
from src.classification_report import evaluate_classifier, plot_round_histories, save_test_report
from src.classification_model import create_classification_model
from federated.algorithms.fedoptimizer import FedOptimizer
from src.utils import get_device, load_checkpoint, save_checkpoint, save_history, set_seed


def _partition_classification_data(data_root: str, config: dict):
    full_train, val_ds, test_ds = build_classification_datasets(
        data_root=data_root,
        image_size=config.get("image_size", 224),
        val_ratio=config.get("val_ratio", 0.15),
        test_ratio=config.get("test_ratio", 0.15),
        seed=config.get("seed", 42),
        dataset_name=config.get("classification_dataset", "auto"),
        validation_root=config.get("validation_root"),
    )
    class_names = full_train.class_names
    train_samples = full_train.samples
    strategy = config.get("partition_strategy", "random")
    if strategy == "by_class":
        grouped = {class_index: [] for class_index in range(len(class_names))}
        for sample in train_samples:
            grouped[sample[1]].append(sample)
        client_samples = {
            class_names[class_index]: samples
            for class_index, samples in grouped.items()
            if samples
        }
    elif strategy == "random":
        rng = random.Random(config.get("seed", 42))
        shuffled = list(train_samples)
        rng.shuffle(shuffled)
        n_clients = config.get("n_clients", 6)
        client_samples = {
            f"client_{index}": shuffled[index::n_clients]
            for index in range(n_clients)
        }
        client_samples = {name: samples for name, samples in client_samples.items() if samples}
    elif strategy == "dirichlet":
        n_clients = config.get("n_clients", 6)
        alpha = config.get("dirichlet_alpha", 0.3)
        if n_clients < 1 or alpha <= 0:
            raise ValueError("Dirichlet partition requires n_clients >= 1 and dirichlet_alpha > 0.")
        rng = np.random.default_rng(config.get("seed", 42))
        by_client = [[] for _ in range(n_clients)]
        for class_index in range(len(class_names)):
            class_samples = [sample for sample in train_samples if sample[1] == class_index]
            rng.shuffle(class_samples)
            proportions = rng.dirichlet(np.full(n_clients, alpha))
            counts = rng.multinomial(len(class_samples), proportions)
            offset = 0
            for client_index, count in enumerate(counts):
                by_client[client_index].extend(class_samples[offset:offset + count])
                offset += count
        for samples in by_client:
            if not samples:
                donor_index = max(range(n_clients), key=lambda index: len(by_client[index]))
                samples.append(by_client[donor_index].pop())
        client_samples = {f"client_{index}": samples for index, samples in enumerate(by_client)}
    else:
        raise ValueError(f"Unknown partition_strategy '{strategy}'")

    train_transform = full_train.transform
    dataset_class = type(full_train)
    clients = {
        name: dataset_class(transform=train_transform, samples=samples)
        for name, samples in client_samples.items()
    }
    return clients, val_ds, test_ds


def _report_client_distributions(
    clients: dict[str, EBHISEGClassificationDataset], output_dir: Path
) -> None:
    """Print and save training-only class counts and proportions per client."""
    total_samples = sum(len(dataset) for dataset in clients.values())
    if not clients or any(len(dataset) == 0 for dataset in clients.values()):
        raise ValueError("Client distribution reporting requires nonempty client datasets.")

    class_names = next(iter(clients.values())).class_names
    report = {"total_samples": total_samples, "clients": {}}
    print("\nClient training distributions (class percentages within each client):")
    for name, dataset in clients.items():
        counts = Counter(label for _, label in dataset.samples)
        n_samples = len(dataset)
        class_counts = {label: counts[index] for index, label in enumerate(class_names)}
        proportions = {label: count / n_samples for label, count in class_counts.items()}
        report["clients"][name] = {
            "n_samples": n_samples,
            "training_share": n_samples / total_samples,
            "class_counts": class_counts,
            "class_proportions": proportions,
        }
        print(f"  {name}: n={n_samples}, {n_samples / total_samples:.2%} of training data")
        print("    " + " | ".join(
            f"{label}: {class_counts[label]} ({proportions[label]:.2%})"
            for label in class_names
        ))

    output_dir.mkdir(parents=True, exist_ok=True)
    save_history(report, output_dir / "client_distribution.json")
    names = list(clients)
    fig, ax = plt.subplots(figsize=(max(9, len(names) * 1.2), 6))
    try:
        bottom = [0.0] * len(names)
        for label in class_names:
            percentages = [
                report["clients"][name]["class_proportions"][label] * 100
                for name in names
            ]
            ax.bar(names, percentages, bottom=bottom, label=label)
            bottom = [base + value for base, value in zip(bottom, percentages)]
        ax.set_xticks(range(len(names)), [
            f"{name}\n(n={len(clients[name])})" for name in names
        ])
        ax.set_ylim(0, 100)
        ax.set_ylabel("Class proportion within client (%)")
        ax.set_xlabel("Client")
        ax.set_title("Client training class distributions")
        ax.legend(title="Tissue class", bbox_to_anchor=(1.02, 1), loc="upper left")
        fig.tight_layout()
        fig.savefig(output_dir / "client_distribution.png", dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)
    print(f"  Distribution JSON and stacked-bar chart saved to: {output_dir}\n")


def _evaluate(model, loader, criterion, device):
    metrics, _, _ = evaluate_classifier(model, loader, criterion, device, loader.dataset.class_names)
    return metrics


def _local_update(global_model, dataset, config, device, algorithm):
    model = copy.deepcopy(global_model).to(device)
    model.train()
    global_parameters = {
        name: parameter.detach().clone()
        for name, parameter in global_model.named_parameters()
    }
    loader = DataLoader(
        dataset,
        batch_size=config.get("batch_size", 16),
        shuffle=True,
        num_workers=config.get("num_workers", 0),
    )
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(
        trainable_params,
        lr=config.get("learning_rate", 1e-3),
        weight_decay=config.get("weight_decay", 1e-4),
    )
    criterion = torch.nn.CrossEntropyLoss()
    loss_sum = 0.0
    examples_seen = 0
    for _ in range(config.get("local_epochs", 3)):
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device, dtype=torch.long)
            optimizer.zero_grad()
            loss = criterion(model(images), targets)
            loss_sum += loss.item() * len(targets)
            examples_seen += len(targets)
            if algorithm == "fedprox":
                proximal_loss = sum(
                    torch.sum((parameter - global_parameters[name]) ** 2)
                    for name, parameter in model.named_parameters()
                    if parameter.requires_grad
                )
                loss = loss + (config.get("mu", 0.01) / 2.0) * proximal_loss
            loss.backward()
            optimizer.step()
    if not examples_seen:
        raise ValueError("Local training requires samples and at least one local epoch.")
    return model.state_dict(), len(dataset), {
        "loss_sum": loss_sum, "examples_seen": examples_seen,
    }


def _fedavg(model, updates):
    total_samples = sum(sample_count for _, sample_count in updates)
    global_state = model.state_dict()
    aggregated = {}
    for key, value in global_state.items():
        if torch.is_floating_point(value):
            aggregated[key] = sum(
                client_state[key].to(value.device) * (sample_count / total_samples)
                for client_state, sample_count in updates
            )
        else:
            aggregated[key] = updates[0][0][key].to(value.device)
    model.load_state_dict(aggregated)


def run_federated_classification(config: dict) -> tuple[list[dict], dict]:
    """Run weighted FedAvg or FedProx for the classification task."""
    algorithm = config.get("fl_algorithm", "fedavg")
    if algorithm not in {"fedavg", "fedprox", "fedoptimizer"}:
        raise NotImplementedError(
            f"Classification supports fedavg, fedprox, and fedoptimizer, got '{algorithm}'."
        )
    set_seed(config.get("seed", 42))
    device = get_device(config.get("device", "auto"))
    output_dir = Path(config.get("output_dir", "outputs")) / "federated_classification"
    output_dir.mkdir(parents=True, exist_ok=True)
    save_history(config, output_dir / "run_config.json")
    clients, val_ds, test_ds = _partition_classification_data(config["data_root"], config)
    class_names = val_ds.class_names
    _report_client_distributions(clients, output_dir)
    val_loader = DataLoader(val_ds, batch_size=config.get("batch_size", 16))
    test_loader = DataLoader(test_ds, batch_size=config.get("batch_size", 16))
    model = create_classification_model(
        config.get("model_type", "unet"),
        len(class_names),
        base_channels=config.get("base_channels", 32),
        pretrained=config.get("pretrained", True),
        freeze_layers=config.get("freeze_layers", None),
    ).to(device)
    criterion = torch.nn.CrossEntropyLoss()
    server_optimizer = None
    if algorithm == "fedoptimizer":
        server_optimizer = FedOptimizer(
            model,
            optimizer=config.get("server_optimizer", "adam"),
            lr=config.get("server_learning_rate", 0.01),
        )
    history: list[dict] = []
    best_f1 = -1.0

    for round_index in range(1, config.get("fl_rounds", 20) + 1):
        client_names = list(clients)
        selected_count = max(1, int(len(client_names) * config.get("client_fraction", 1.0)))
        selected = random.sample(client_names, selected_count)
        global_model = model.to(device)
        updates = [
            _local_update(global_model, clients[name], config, device, algorithm)
            for name in selected
        ]
        client_states = [(state, count) for state, count, _ in updates]
        if server_optimizer is None:
            _fedavg(global_model, client_states)
        else:
            server_optimizer.aggregate(client_states)
        train_loss = sum(stats["loss_sum"] for _, _, stats in updates) / sum(
            stats["examples_seen"] for _, _, stats in updates
        )
        metrics = _evaluate(global_model, val_loader, criterion, device)
        history.append({"round": round_index, "train_loss": train_loss, **metrics})
        print(f"Round {round_index}: train_loss={train_loss:.6f}, validation={metrics}")
        if metrics["f1_macro"] > best_f1:
            best_f1 = metrics["f1_macro"]
            save_checkpoint(global_model, None, round_index, metrics, output_dir / "best_model.pt")

    saved_history = {"rounds": history, "metric_aggregation": "dataset"}
    save_history(saved_history, output_dir / "fl_history.json")
    plot_round_histories({config.get("model_type", "classifier"): saved_history}, output_dir / "figures")
    best_round, _ = load_checkpoint(output_dir / "best_model.pt", model)
    test_metrics, targets, predictions = evaluate_classifier(model, test_loader, criterion, device, class_names)
    save_test_report(targets, predictions, class_names, test_metrics, output_dir / "figures", {
        "checkpoint_round": best_round, "config": config,
        "split": "image-level; patient independence not verified",
        "validation_source": config.get("validation_root", "held-out split from training root"),
        "test_source": config["data_root"],
        "checkpoint_selection": "dataset-level validation macro-F1",
    })
    print(f"Test: {test_metrics}")
    return history, test_metrics
