"""
General-purpose utilities shared across training and evaluation:
reproducibility seeding, class-imbalance handling, and checkpoint helpers.
"""

import json
import os
import random
from collections import Counter
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler


def set_seed(seed: int = 42) -> None:
    """Seed python, numpy, and torch (CPU + CUDA) RNGs for reproducibility.

    Args:
        seed: The seed value to apply everywhere.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_class_weighted_sampler(labels: Sequence[int]) -> WeightedRandomSampler:
    """Build a WeightedRandomSampler that inversely weights samples by class
    frequency, so that a training epoch effectively sees a balanced class
    distribution despite RAVDESS's per-class imbalance (neutral+calm merged
    class is roughly 2x the size of the others).

    Args:
        labels: Integer class label for every sample in the training set,
            in dataset order.

    Returns:
        A WeightedRandomSampler ready to be passed to a DataLoader.
    """
    counts = Counter(labels)
    num_classes = max(counts.keys()) + 1
    class_weights = [1.0 / counts.get(c, 1) for c in range(num_classes)]
    sample_weights = [class_weights[label] for label in labels]
    return WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )


def compute_class_weights(labels: Sequence[int], num_classes: int) -> torch.Tensor:
    """Compute inverse-frequency class weights for use in a weighted
    CrossEntropyLoss, normalized so the weights sum to `num_classes`
    (keeps the effective loss magnitude comparable to an unweighted loss).

    Args:
        labels: Integer class label for every training sample.
        num_classes: Total number of classes.

    Returns:
        A 1D float tensor of shape [num_classes].
    """
    counts = Counter(labels)
    weights = torch.tensor(
        [1.0 / counts.get(c, 1) for c in range(num_classes)], dtype=torch.float
    )
    return weights / weights.sum() * num_classes


def save_json(obj: dict, path: str) -> None:
    """Write a dict to disk as pretty-printed JSON, creating parent dirs.

    Args:
        obj: The dict to serialize.
        path: Destination file path.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
