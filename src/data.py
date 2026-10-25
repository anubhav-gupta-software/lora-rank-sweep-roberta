"""GLUE SST-2 loading and the fixed development split.

The official validation split is never used here. Final evaluation reads it
later, after learning-rate selection is finished.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from datasets import load_dataset

DATASET_NAME = "glue"
DATASET_CONFIG = "sst2"
SEED = 42
N_DEV = 2000
ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "data" / "splits"

LABEL_NAMES = {0: "negative", 1: "positive"}


def load_sst2():
    """Load GLUE SST-2. Returns the Hugging Face DatasetDict."""
    return load_dataset(DATASET_NAME, DATASET_CONFIG)


def stratified_dev_indices(labels: np.ndarray, n_dev: int, seed: int) -> tuple[np.ndarray, dict[int, int]]:
    """Sample a stratified dev set without replacement.

    Allocation uses the largest-remainder method so the per-label counts sum
    to ``n_dev``. Extra examples go to the largest fractional part. Ties go
    to the smaller label id.
    """
    labels = np.asarray(labels)
    if labels.ndim != 1:
        raise ValueError("labels must be a 1-D array")
    classes = [int(c) for c in np.unique(labels)]
    counts = {c: int(np.count_nonzero(labels == c)) for c in classes}
    total = sum(counts.values())
    if n_dev <= 0 or n_dev >= total:
        raise ValueError(f"n_dev must be between 1 and {total - 1}, got {n_dev}")

    raw = {c: n_dev * counts[c] / total for c in classes}
    alloc = {c: int(np.floor(raw[c])) for c in classes}
    remainder = n_dev - sum(alloc.values())
    order = sorted(classes, key=lambda c: (raw[c] - alloc[c], -c), reverse=True)
    for label in order[:remainder]:
        alloc[label] += 1

    rng = np.random.default_rng(seed)
    chosen = []
    for label in classes:
        pool = np.flatnonzero(labels == label)
        pick = rng.choice(pool, size=alloc[label], replace=False)
        chosen.append(pick)
    dev = np.sort(np.concatenate(chosen))
    return dev, alloc


def train_indices_from_dev(n_train: int, dev_indices: np.ndarray) -> np.ndarray:
    """Return every training index that is not in the dev set, sorted."""
    mask = np.ones(n_train, dtype=bool)
    mask[np.asarray(dev_indices)] = False
    return np.flatnonzero(mask)


def _counts_for(labels: np.ndarray, indices: np.ndarray) -> dict[str, int]:
    subset = labels[np.asarray(indices)]
    return {LABEL_NAMES[int(c)]: int(np.count_nonzero(subset == c)) for c in np.unique(subset)}


def build_split(train_labels: np.ndarray, n_dev: int = N_DEV, seed: int = SEED) -> dict:
    """Build the train/dev index split and the metadata saved next to it."""
    dev, alloc = stratified_dev_indices(train_labels, n_dev, seed)
    train = train_indices_from_dev(len(train_labels), dev)
    if len(dev) != n_dev:
        raise RuntimeError(f"dev split has {len(dev)} examples, expected {n_dev}")
    if len(train) + len(dev) != len(train_labels):
        raise RuntimeError("train and dev indices do not cover the training split")
    if len(np.intersect1d(train, dev)) != 0:
        raise RuntimeError("train and dev indices overlap")

    return {
        "dataset": f"{DATASET_NAME}/{DATASET_CONFIG}",
        "source_split": "train",
        "seed": seed,
        "n_dev": n_dev,
        "method": (
            "stratified sample without replacement; largest-remainder allocation; "
            "numpy.random.Generator; indices sorted after sampling"
        ),
        "label_names": {str(k): v for k, v in LABEL_NAMES.items()},
        "allocation": {LABEL_NAMES[k]: v for k, v in alloc.items()},
        "source_label_counts": _counts_for(train_labels, np.arange(len(train_labels))),
        "dev_label_counts": _counts_for(train_labels, dev),
        "train_label_counts": _counts_for(train_labels, train),
        "source_size": int(len(train_labels)),
        "train_size": int(len(train)),
        "dev_size": int(len(dev)),
        "dev_indices": dev.tolist(),
        "train_indices": train.tolist(),
    }


def save_split(split: dict, split_dir: Path = SPLIT_DIR) -> None:
    """Write metadata and index files. Index lists are compact JSON."""
    split_dir.mkdir(parents=True, exist_ok=True)
    meta = {k: v for k, v in split.items() if k not in {"dev_indices", "train_indices"}}
    (split_dir / "split_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    (split_dir / "dev_indices.json").write_text(json.dumps(split["dev_indices"]))
    (split_dir / "train_indices.json").write_text(json.dumps(split["train_indices"]))


def load_split(split_dir: Path = SPLIT_DIR) -> dict:
    """Load the saved split. Raises FileNotFoundError if it has not been built."""
    meta = json.loads((split_dir / "split_meta.json").read_text())
    meta["dev_indices"] = json.loads((split_dir / "dev_indices.json").read_text())
    meta["train_indices"] = json.loads((split_dir / "train_indices.json").read_text())
    return meta


def apply_split(dataset_dict, split: dict | None = None):
    """Return ``(train, dev)`` datasets from the saved indices.

    ``dataset_dict`` is the object returned by :func:`load_sst2`. The official
    validation split is not selected.
    """
    if split is None:
        split = load_split()
    source = dataset_dict["train"]
    train = source.select(split["train_indices"])
    dev = source.select(split["dev_indices"])
    return train, dev
