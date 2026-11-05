"""Select the full fine-tuning learning rate on the SST-2 development split.

Trains full RoBERTa-base for three epochs at each candidate learning rate.
Scores every run on the 2,000-example development holdout. Writes the winner
to configs/full_learning_rate.json. Does not touch the official validation
split.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import ROBERTA_SST2_FULL_LR, save_full_learning_rate  # noqa: E402
from src.train import SEED  # noqa: E402
from src.train_full import train_full  # noqa: E402

# Fairseq / Liu et al. RoBERTa SST-2 uses 1e-5. This grid brackets that value.
CANDIDATES = [1e-5, 2e-5, 3e-5, 5e-5]
SELECTION_RULE = (
    "highest development accuracy; exact ties prefer Liu et al. / fairseq 1e-5; "
    "remaining ties prefer the smaller learning rate"
)


def choose_learning_rate(rows: list[dict]) -> dict:
    best_accuracy = max(row["accuracy"] for row in rows)
    tied = [row for row in rows if row["accuracy"] == best_accuracy]
    paper = [row for row in tied if abs(row["learning_rate"] - ROBERTA_SST2_FULL_LR) < 1e-12]
    if paper:
        return paper[0]
    return min(tied, key=lambda row: row["learning_rate"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=float, nargs="+", default=CANDIDATES)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--per-device-batch-size", type=int, default=32)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    args = parser.parse_args()

    rows = []
    for learning_rate in args.candidates:
        print(f"\n=== full FT LR selection: lr={learning_rate:g} ===\n")
        results = train_full(
            learning_rate=learning_rate,
            eval_split="dev",
            purpose="lr_selection",
            force=args.force,
            per_device_batch_size=args.per_device_batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
        )
        rows.append(
            {
                "learning_rate": learning_rate,
                "accuracy": results["accuracy"],
                "eval_loss": results["eval_loss"],
                "train_runtime_seconds": results["train_runtime_seconds"],
                "peak_allocated_gpu_memory_bytes": results["peak_allocated_gpu_memory_bytes"],
                "total_trainable_parameters": results["total_trainable_parameters"],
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
        "method": "full fine-tuning learning-rate selection on the development split",
        "eval_split": "dev",
        "seed": SEED,
        "epochs": 3,
        "candidates": list(args.candidates),
        "selection_rule": SELECTION_RULE,
        "paper_reference_learning_rate": ROBERTA_SST2_FULL_LR,
        "per_device_batch_size": args.per_device_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "runs": rows,
        "chosen_learning_rate": winner["learning_rate"],
        "chosen_dev_accuracy": winner["accuracy"],
    }
    save_full_learning_rate(winner["learning_rate"], selection)

    print("\n=== selection summary ===")
    for row in rows:
        mark = " <-- chosen" if row["learning_rate"] == winner["learning_rate"] else ""
        print(f"lr={row['learning_rate']:g}  dev_acc={row['accuracy']:.4f}{mark}")
    print(f"\nlocked full fine-tuning learning rate: {winner['learning_rate']:g}")
    print("wrote configs/full_learning_rate.json")
    print("wrote configs/full_lr_selection.json")


if __name__ == "__main__":
    main()
