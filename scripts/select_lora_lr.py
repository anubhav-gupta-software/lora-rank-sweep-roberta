"""Select one LoRA learning rate on the SST-2 development split.

Trains rank-8 query+value LoRA for three epochs at each candidate learning
rate. Scores every run on the 2,000-example development holdout. Writes the
winner to configs/lora_learning_rate.json. Does not touch the official
validation split. Does not select the full fine-tuning learning rate.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import PAPER_LORA_LR, save_lora_learning_rate  # noqa: E402
from src.train import SEED, train_lora  # noqa: E402

# Hu et al. RoBERTa-base LoRA SST-2 uses 5e-4. This grid brackets that value.
CANDIDATES = [1e-4, 2e-4, 5e-4, 1e-3]
RANK = 8
TARGET_MODULES = ["query", "value"]
SELECTION_RULE = (
    "highest development accuracy; exact ties prefer Hu et al. 5e-4; "
    "remaining ties prefer the smaller learning rate"
)


def choose_learning_rate(rows: list[dict]) -> dict:
    """Pick the winning row from completed candidate runs."""
    best_accuracy = max(row["accuracy"] for row in rows)
    tied = [row for row in rows if row["accuracy"] == best_accuracy]
    paper = [row for row in tied if abs(row["learning_rate"] - PAPER_LORA_LR) < 1e-12]
    if paper:
        return paper[0]
    return min(tied, key=lambda row: row["learning_rate"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidates",
        type=float,
        nargs="+",
        default=CANDIDATES,
        help="learning rates to try on the development split",
    )
    parser.add_argument("--force", action="store_true", help="overwrite existing candidate runs")
    args = parser.parse_args()

    rows = []
    for learning_rate in args.candidates:
        print(f"\n=== LoRA LR selection: rank={RANK} lr={learning_rate:g} ===\n")
        results = train_lora(
            learning_rate=learning_rate,
            rank=RANK,
            target_modules=TARGET_MODULES,
            eval_split="dev",
            purpose="lr_selection",
            force=args.force,
        )
        rows.append(
            {
                "learning_rate": learning_rate,
                "accuracy": results["accuracy"],
                "eval_loss": results["eval_loss"],
                "train_runtime_seconds": results["train_runtime_seconds"],
                "peak_allocated_gpu_memory_bytes": results["peak_allocated_gpu_memory_bytes"],
                "lora_trainable_parameters": results["lora_trainable_parameters"],
                "reported": results["reported"],
                "purpose": results["purpose"],
                "output_dir": results["output_dir"],
                "device": results["device"],
                "gpu": results["gpu"],
            }
        )
        print(
            f"lr={learning_rate:g}  dev accuracy={results['accuracy']:.4f}  "
            f"seconds={results['train_runtime_seconds']:.1f}"
        )

    winner = choose_learning_rate(rows)
    selection = {
        "method": "LoRA learning-rate selection on the development split",
        "rank": RANK,
        "target_modules": TARGET_MODULES,
        "eval_split": "dev",
        "seed": SEED,
        "epochs": 3,
        "candidates": list(args.candidates),
        "selection_rule": SELECTION_RULE,
        "paper_reference_learning_rate": PAPER_LORA_LR,
        "runs": rows,
        "chosen_learning_rate": winner["learning_rate"],
        "chosen_dev_accuracy": winner["accuracy"],
    }
    save_lora_learning_rate(winner["learning_rate"], selection)

    print("\n=== selection summary ===")
    for row in rows:
        mark = " <-- chosen" if row["learning_rate"] == winner["learning_rate"] else ""
        print(f"lr={row['learning_rate']:g}  dev_acc={row['accuracy']:.4f}{mark}")
    print(f"\nlocked learning rate: {winner['learning_rate']:g}")
    print("wrote configs/lora_learning_rate.json")
    print("wrote configs/lora_lr_selection.json")


if __name__ == "__main__":
    main()
