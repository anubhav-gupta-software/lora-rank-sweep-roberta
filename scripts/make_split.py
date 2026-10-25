"""Create the fixed SST-2 development split and write it under data/splits."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import N_DEV, SEED, SPLIT_DIR, build_split, load_sst2, save_split  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="overwrite an existing split")
    args = parser.parse_args()

    meta_path = SPLIT_DIR / "split_meta.json"
    if meta_path.exists() and not args.force:
        print(f"Split already exists at {SPLIT_DIR}. Pass --force to rebuild it.")
        return

    dataset = load_sst2()
    labels = dataset["train"]["label"]
    split = build_split(labels, n_dev=N_DEV, seed=SEED)
    split["official_validation_size"] = len(dataset["validation"])
    split["official_validation_used_for_split"] = False
    save_split(split)

    print(f"Wrote split to {SPLIT_DIR}")
    print(f"source train: {split['source_size']}  {split['source_label_counts']}")
    print(f"train:        {split['train_size']}  {split['train_label_counts']}")
    print(f"dev:          {split['dev_size']}  {split['dev_label_counts']}")
    print(f"official validation (untouched): {split['official_validation_size']}")


if __name__ == "__main__":
    main()
