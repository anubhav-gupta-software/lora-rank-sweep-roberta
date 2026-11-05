"""Train one RoBERTa-base LoRA run. The learning rate has no default."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.train import EPOCHS, train_lora  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument(
        "--target-modules",
        nargs="+",
        default=["query", "value"],
        help="attention projections that receive LoRA",
    )
    parser.add_argument("--eval-split", choices=["dev", "validation"], default="dev")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--max-steps", type=int, default=-1, help="override epochs; for smoke tests")
    parser.add_argument("--max-train-samples", type=int, default=None, help="truncate train; for smoke tests")
    parser.add_argument("--max-eval-samples", type=int, default=None, help="truncate eval; for smoke tests")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--force", action="store_true", help="overwrite an existing results file")
    args = parser.parse_args()

    if args.eval_split == "validation":
        print("Evaluating on the official SST-2 validation split. Use this only for final numbers.")

    try:
        results = train_lora(
            learning_rate=args.learning_rate,
            rank=args.rank,
            target_modules=args.target_modules,
            eval_split=args.eval_split,
            epochs=args.epochs,
            max_steps=args.max_steps,
            max_train_samples=args.max_train_samples,
            max_eval_samples=args.max_eval_samples,
            output_dir=args.output_dir,
            fp16=args.fp16,
            force=args.force,
        )
    except FileExistsError as error:
        print(error)
        return
    print(f"accuracy: {results['accuracy']:.4f} on {results['eval_examples']} {results['config']['eval_split']} examples")
    print(f"lora parameters: {results['lora_trainable_parameters']}")
    print(f"classification head parameters: {results['classification_head_parameters']}")
    print(f"total trainable parameters: {results['total_trainable_parameters']}")
    print(f"train seconds: {results['train_runtime_seconds']:.1f}")
    print(f"peak GPU bytes: {results['peak_allocated_gpu_memory_bytes']}")
    print(f"device: {results['device']}")
    print(f"reported: {results['reported']}")
    print(f"wrote {results['output_dir']}")


if __name__ == "__main__":
    main()
