"""Run the matched-budget LoRA placement ablation.

Compares:
  A: query+value at rank 8  (294,912 LoRA params)
  B: query-only at rank 16  (294,912 LoRA params)

Uses the locked LoRA learning rate. Scores on the official SST-2 validation
split. Arm A reuses the committed rank-sweep r=8 result by default. Arm B is
trained. Writes results/ablation.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_lora_learning_rate  # noqa: E402
from src.train import SEED, expected_lora_parameters, train_lora  # noqa: E402

RESULTS_PATH = ROOT / "results" / "ablation.json"
RANK_SWEEP_PATH = ROOT / "results" / "rank_sweep.json"
MATCHED_PARAMS = expected_lora_parameters(8, ["query", "value"])
assert MATCHED_PARAMS == expected_lora_parameters(16, ["query"])
assert MATCHED_PARAMS == 294912


def _row_from_train(
    arm: str,
    label: str,
    rank: int,
    modules: list[str],
    results: dict,
    learning_rate: float,
    source: str,
) -> dict:
    return {
        "arm": arm,
        "label": label,
        "rank": rank,
        "target_modules": modules,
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
        "purpose": results.get("purpose", "experiment"),
        "seed": SEED,
        "device": results["device"],
        "gpu": results["gpu"],
        "output_dir": results.get("output_dir"),
        "source": source,
    }


def _arm_a_from_sweep(learning_rate: float) -> dict:
    if not RANK_SWEEP_PATH.is_file():
        raise FileNotFoundError(f"Missing {RANK_SWEEP_PATH}; needed to reuse r=8 for arm A")
    sweep = json.loads(RANK_SWEEP_PATH.read_text())
    row = next(r for r in sweep["runs"] if int(r["rank"]) == 8)
    if int(row["lora_trainable_parameters"]) != MATCHED_PARAMS:
        raise RuntimeError(f"rank-sweep r=8 params {row['lora_trainable_parameters']} != {MATCHED_PARAMS}")
    return {
        "arm": "A",
        "label": "query+value",
        "rank": 8,
        "target_modules": ["query", "value"],
        "learning_rate": learning_rate,
        "accuracy": row["accuracy"],
        "eval_loss": row["eval_loss"],
        "lora_trainable_parameters": row["lora_trainable_parameters"],
        "classification_head_parameters": row["classification_head_parameters"],
        "total_trainable_parameters": row["total_trainable_parameters"],
        "train_runtime_seconds": row["train_runtime_seconds"],
        "peak_allocated_gpu_memory_bytes": row["peak_allocated_gpu_memory_bytes"],
        "train_examples": row["train_examples"],
        "eval_examples": row["eval_examples"],
        "reported": row["reported"],
        "purpose": row["purpose"],
        "seed": SEED,
        "device": row["device"],
        "gpu": row["gpu"],
        "output_dir": row.get("output_dir"),
        "source": "results/rank_sweep.json",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--retrain-a",
        action="store_true",
        help="retrain arm A instead of reusing rank-sweep r=8",
    )
    parser.add_argument("--force", action="store_true", help="overwrite existing adapter runs")
    args = parser.parse_args()

    learning_rate = load_lora_learning_rate()
    print(f"locked LoRA learning rate: {learning_rate:g}")
    print(f"matched LoRA params: {MATCHED_PARAMS}")
    print("eval split: official validation")

    if args.retrain_a:
        print("\n=== Arm A: query+value rank=8 (retrain) ===\n")
        results_a = train_lora(
            learning_rate=learning_rate,
            rank=8,
            target_modules=["query", "value"],
            eval_split="validation",
            purpose="experiment",
            force=args.force,
        )
        arm_a = _row_from_train(
            "A", "query+value", 8, ["query", "value"], results_a, learning_rate, "retrained"
        )
    else:
        print("\n=== Arm A: query+value rank=8 (reuse rank sweep) ===\n")
        arm_a = _arm_a_from_sweep(learning_rate)
        print(
            f"arm=A  val_acc={arm_a['accuracy']:.4f}  "
            f"lora_params={arm_a['lora_trainable_parameters']}  "
            f"source={arm_a['source']}"
        )

    print("\n=== Arm B: query-only rank=16 (train) ===\n")
    results_b = train_lora(
        learning_rate=learning_rate,
        rank=16,
        target_modules=["query"],
        eval_split="validation",
        purpose="experiment",
        force=args.force,
    )
    arm_b = _row_from_train(
        "B", "query-only", 16, ["query"], results_b, learning_rate, "trained"
    )

    for arm in (arm_a, arm_b):
        if int(arm["lora_trainable_parameters"]) != MATCHED_PARAMS:
            raise RuntimeError(
                f"arm {arm['arm']} params {arm['lora_trainable_parameters']} != {MATCHED_PARAMS}"
            )

    delta_pp = 100.0 * (arm_a["accuracy"] - arm_b["accuracy"])
    summary = {
        "method": "matched-budget LoRA placement ablation on RoBERTa-base SST-2",
        "learning_rate": learning_rate,
        "learning_rate_source": "configs/lora_learning_rate.json",
        "eval_split": "validation",
        "seed": SEED,
        "epochs": 3,
        "matched_lora_parameters": MATCHED_PARAMS,
        "single_seed": True,
        "accuracy_delta_A_minus_B_pp": delta_pp,
        "runs": [arm_a, arm_b],
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(summary, indent=2) + "\n")

    print("\n=== ablation summary ===")
    for row in summary["runs"]:
        peak = row["peak_allocated_gpu_memory_bytes"]
        peak_gb = None if peak is None else peak / 1024**3
        print(
            f"arm={row['arm']}  {row['label']:<12}  r={row['rank']:<3}  "
            f"val_acc={row['accuracy']:.4f}  "
            f"lora_params={row['lora_trainable_parameters']}  "
            f"peak_gb={peak_gb if peak_gb is None else round(peak_gb, 3)}  "
            f"source={row['source']}"
        )
    print(f"A - B = {delta_pp:+.2f} pp")
    print(f"\nwrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
