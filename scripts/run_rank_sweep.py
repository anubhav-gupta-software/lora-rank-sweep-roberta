"""Run the LoRA rank sweep on RoBERTa-base for SST-2.

Uses the locked LoRA learning rate. Trains ranks 1, 2, 4, 8, 16, 32, 64 with
query+value adapters. Scores every run on the official SST-2 validation
split. Writes results/rank_sweep.json. Does not train the full fine-tuning
baseline or the query-only ablation.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_lora_learning_rate  # noqa: E402
from src.train import SEED, train_lora  # noqa: E402

RANKS = [1, 2, 4, 8, 16, 32, 64]
TARGET_MODULES = ["query", "value"]
RESULTS_PATH = ROOT / "results" / "rank_sweep.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ranks",
        type=int,
        nargs="+",
        default=RANKS,
        help="LoRA ranks to train",
    )
    parser.add_argument("--force", action="store_true", help="overwrite existing rank runs")
    args = parser.parse_args()

    learning_rate = load_lora_learning_rate()
    print(f"locked LoRA learning rate: {learning_rate:g}")
    print(f"ranks: {args.ranks}")
    print("eval split: official validation")

    rows = []
    for rank in args.ranks:
        print(f"\n=== LoRA rank sweep: rank={rank} lr={learning_rate:g} ===\n")
        results = train_lora(
            learning_rate=learning_rate,
            rank=rank,
            target_modules=TARGET_MODULES,
            eval_split="validation",
            purpose="experiment",
            force=args.force,
        )
        rows.append(
            {
                "rank": rank,
                "learning_rate": learning_rate,
                "accuracy": results["accuracy"],
                "eval_loss": results["eval_loss"],
                "lora_trainable_parameters": results["lora_trainable_parameters"],
                "classification_head_parameters": results["classification_head_parameters"],
                "total_trainable_parameters": results["total_trainable_parameters"],
                "train_runtime_seconds": results["train_runtime_seconds"],
                "peak_allocated_gpu_memory_bytes": results["peak_allocated_gpu_memory_bytes"],
                "train_examples": results["train_examples"],
                "eval_examples": results["eval_examples"],
                "reported": results["reported"],
                "purpose": results["purpose"],
                "seed": SEED,
                "device": results["device"],
                "gpu": results["gpu"],
                "output_dir": results["output_dir"],
            }
        )
        peak = results["peak_allocated_gpu_memory_bytes"]
        peak_gb = None if peak is None else peak / 1024**3
        print(
            f"rank={rank}  val_acc={results['accuracy']:.4f}  "
            f"lora_params={results['lora_trainable_parameters']}  "
            f"seconds={results['train_runtime_seconds']:.1f}  "
            f"peak_gb={peak_gb if peak_gb is None else round(peak_gb, 3)}"
        )

    summary = {
        "method": "LoRA rank sweep on RoBERTa-base SST-2",
        "learning_rate": learning_rate,
        "learning_rate_source": "configs/lora_learning_rate.json",
        "target_modules": TARGET_MODULES,
        "eval_split": "validation",
        "seed": SEED,
        "epochs": 3,
        "ranks": list(args.ranks),
        "single_seed": True,
        "runs": rows,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(summary, indent=2) + "\n")

    print("\n=== rank sweep summary ===")
    for row in rows:
        print(
            f"rank={row['rank']:<3}  val_acc={row['accuracy']:.4f}  "
            f"lora_params={row['lora_trainable_parameters']:<8}  "
            f"seconds={row['train_runtime_seconds']:.1f}"
        )
    print(f"\nwrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
