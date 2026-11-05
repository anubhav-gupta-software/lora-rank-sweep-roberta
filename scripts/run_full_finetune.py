"""Train the full fine-tuning baseline with the locked learning rate.

Scores on the official SST-2 validation split and writes
results/full_finetune.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_full_learning_rate  # noqa: E402
from src.train import SEED  # noqa: E402
from src.train_full import train_full  # noqa: E402

RESULTS_PATH = ROOT / "results" / "full_finetune.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--per-device-batch-size", type=int, default=32)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    args = parser.parse_args()

    learning_rate = load_full_learning_rate()
    print(f"locked full fine-tuning learning rate: {learning_rate:g}")
    print("eval split: official validation")

    results = train_full(
        learning_rate=learning_rate,
        eval_split="validation",
        purpose="experiment",
        force=args.force,
        per_device_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
    )

    summary = {
        "method": "full fine-tuning baseline on RoBERTa-base SST-2",
        "learning_rate": learning_rate,
        "learning_rate_source": "configs/full_learning_rate.json",
        "eval_split": "validation",
        "seed": SEED,
        "epochs": 3,
        "single_seed": True,
        "run": {
            "accuracy": results["accuracy"],
            "eval_loss": results["eval_loss"],
            "lora_trainable_parameters": results["lora_trainable_parameters"],
            "total_trainable_parameters": results["total_trainable_parameters"],
            "total_model_parameters": results["total_model_parameters"],
            "train_runtime_seconds": results["train_runtime_seconds"],
            "peak_allocated_gpu_memory_bytes": results["peak_allocated_gpu_memory_bytes"],
            "train_examples": results["train_examples"],
            "eval_examples": results["eval_examples"],
            "reported": results["reported"],
            "purpose": results["purpose"],
            "device": results["device"],
            "gpu": results["gpu"],
            "config": results["config"],
            "output_dir": results["output_dir"],
        },
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(summary, indent=2) + "\n")

    peak = results["peak_allocated_gpu_memory_bytes"]
    peak_gb = None if peak is None else round(peak / 1024**3, 3)
    print(
        f"val_acc={results['accuracy']:.4f}  "
        f"trainable={results['total_trainable_parameters']}  "
        f"seconds={results['train_runtime_seconds']:.1f}  "
        f"peak_gb={peak_gb}"
    )
    print(f"wrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
