"""End-to-end smoke test for graders (tiny subset, few steps).

Runs a truncated LoRA train so a clean clone can prove the pipeline works
without reproducing the full T4 experiments. Marks the run reported=false.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import SPLIT_DIR  # noqa: E402
from src.train import train_lora  # noqa: E402


def main() -> None:
    if not (SPLIT_DIR / "dev_indices.json").is_file():
        raise FileNotFoundError(
            f"Missing development split under {SPLIT_DIR}. "
            "Run: python scripts/make_split.py"
        )

    results = train_lora(
        learning_rate=1e-4,
        rank=8,
        target_modules=["query", "value"],
        eval_split="dev",
        max_steps=20,
        max_train_samples=64,
        max_eval_samples=32,
        force=True,
        purpose="experiment",
    )

    print("SMOKE OK")
    print(f"reported: {results['reported']} (expected false)")
    print(f"lora parameters: {results['lora_trainable_parameters']}")
    print(f"accuracy: {results['accuracy']:.4f} on {results['eval_examples']} dev examples")
    print(f"device: {results['device']}")
    print(f"wrote: {results['output_dir']}")
    if results["reported"]:
        raise SystemExit("smoke run should have reported=false")
    if results["lora_trainable_parameters"] != 294912:
        raise SystemExit("unexpected LoRA parameter count")


if __name__ == "__main__":
    main()
