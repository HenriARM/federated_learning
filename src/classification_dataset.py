"""Image classification datasets used in the pathology experiments."""

from __future__ import annotations

import random
from pathlib import Path

import albumentations as A
import numpy as np
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import Dataset

from src.dataset import CLASSES as EBHI_CLASSES

NCT_CRC_CLASSES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]


class EBHISEGClassificationDataset(Dataset):
    """Load pathology images and return ``(image, class_index)`` pairs.

    EBHI-SEG uses ``<class>/image/*.png``; NCT-CRC-HE uses
    ``<class>/*.(tif|tiff|png|jpg|jpeg)``. Class order is explicit so labels
    remain stable across runs and reports.
    """

    def __init__(
        self,
        data_root: str | None = None,
        transform: A.Compose | None = None,
        samples: list[tuple[str, int]] | None = None,
        class_names: list[str] | None = None,
    ) -> None:
        self.transform = transform
        self.class_names = list(class_names or EBHI_CLASSES)

        if samples is not None:
            self.samples = list(samples)
        else:
            if data_root is None:
                raise ValueError("data_root is required when samples is not provided")
            self.samples = self._load_samples(Path(data_root), self.class_names)

    @staticmethod
    def _load_samples(data_root: Path, class_names: list[str]) -> list[tuple[str, int]]:
        samples: list[tuple[str, int]] = []
        extensions = ("*.png", "*.tif", "*.tiff", "*.jpg", "*.jpeg")
        for class_index, class_name in enumerate(class_names):
            image_dir = data_root / class_name / "image"
            if image_dir.is_dir():
                directories = [image_dir]
            else:
                directories = [data_root / class_name]
            for directory in directories:
                if directory.is_dir():
                    paths = sorted({path for pattern in extensions for path in directory.glob(pattern)})
                    samples.extend((str(path), class_index) for path in paths)
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        image_path, class_index = self.samples[index]
        with Image.open(image_path) as source:
            image = np.array(source.convert("RGB"))

        if self.transform is not None:
            image = self.transform(image=image)["image"]

        return image, class_index


class NCTCRCClassificationDataset(EBHISEGClassificationDataset):
    """NCT-CRC-HE dataset with nine folder-derived labels and TIFF images."""

    def __init__(
        self,
        data_root: str | None = None,
        transform: A.Compose | None = None,
        samples: list[tuple[str, int]] | None = None,
        class_names: list[str] | None = None,
    ) -> None:
        super().__init__(
            data_root=data_root,
            transform=transform,
            samples=samples,
            class_names=class_names or NCT_CRC_CLASSES,
        )

    @staticmethod
    def _load_samples(data_root: Path, class_names: list[str]) -> list[tuple[str, int]]:
        samples: list[tuple[str, int]] = []
        for class_index, class_name in enumerate(class_names):
            class_dir = data_root / class_name
            paths = sorted([
                *class_dir.glob("*.tif"), *class_dir.glob("*.tiff"),
                *class_dir.glob("*.png"), *class_dir.glob("*.jpg"), *class_dir.glob("*.jpeg"),
            ])
            samples.extend((str(path), class_index) for path in paths)
        return samples


def split_classification_samples(
    samples: list[tuple[str, int]],
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[tuple[str, int]], list[tuple[str, int]], list[tuple[str, int]]]:
    """Split samples per class so every sufficiently large class is represented."""
    rng = random.Random(seed)
    by_class: dict[int, list[tuple[str, int]]] = {}
    for sample in samples:
        by_class.setdefault(sample[1], []).append(sample)

    train: list[tuple[str, int]] = []
    val: list[tuple[str, int]] = []
    test: list[tuple[str, int]] = []
    for class_samples in by_class.values():
        shuffled = list(class_samples)
        rng.shuffle(shuffled)
        n_test = max(1, int(len(shuffled) * test_ratio)) if test_ratio > 0 else 0
        n_val = max(1, int(len(shuffled) * val_ratio)) if val_ratio > 0 else 0
        if len(shuffled) <= n_test + n_val:
            train.extend(shuffled)
            continue
        test.extend(shuffled[:n_test])
        val.extend(shuffled[n_test : n_test + n_val])
        train.extend(shuffled[n_test + n_val :])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def build_classification_datasets(
    data_root: str,
    image_size: int = 224,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    dataset_name: str = "auto",
    validation_root: str | None = None,
) -> tuple[
    EBHISEGClassificationDataset,
    EBHISEGClassificationDataset,
    EBHISEGClassificationDataset,
]:
    """Build augmented train and deterministic validation/test datasets."""
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    train_transform = A.Compose(
        [
            A.Resize(image_size, image_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05, p=0.5
            ),
            A.GaussianBlur(blur_limit=(3, 5), p=0.2),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ]
    )
    eval_transform = A.Compose(
        [A.Resize(image_size, image_size), A.Normalize(mean=mean, std=std), ToTensorV2()]
    )

    if dataset_name == "auto":
        root = Path(data_root)
        dataset_name = "nct_crc" if all((root / name).is_dir() for name in NCT_CRC_CLASSES) else "ebhi_seg"
    if dataset_name == "nct_crc":
        class_names = NCT_CRC_CLASSES
        dataset_class = NCTCRCClassificationDataset
    elif dataset_name == "ebhi_seg":
        class_names = EBHI_CLASSES
        dataset_class = EBHISEGClassificationDataset
    else:
        raise ValueError(f"Unknown classification dataset '{dataset_name}'.")

    all_samples = dataset_class(data_root=data_root).samples
    if not all_samples:
        raise ValueError(f"No classification images found under {data_root} for {dataset_name}.")
    train_samples, val_samples, test_samples = split_classification_samples(
        all_samples,
        val_ratio=0.0 if validation_root else val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )
    if validation_root:
        val_samples = dataset_class(data_root=validation_root).samples
        if not val_samples:
            raise ValueError(f"No validation images found under {validation_root}.")
    return (
        dataset_class(transform=train_transform, samples=train_samples),
        dataset_class(transform=eval_transform, samples=val_samples),
        dataset_class(transform=eval_transform, samples=test_samples),
    )
