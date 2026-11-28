"""Failure analysis for the LoRA rank sweep and placement ablation.

Always summarizes underperforming configs from committed JSON.

With --with-errors, loads (or trains) selected adapters and writes
representative official-validation misclassifications into
results/failure_analysis.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_lora_learning_rate  # noqa: E402
from src.data import LABEL_NAMES, load_sst2  # noqa: E402
from src.train import (  # noqa: E402
    BATCH_SIZE,
    MAX_LENGTH,
    MODEL_NAME,
    SEED,
    default_output_dir,
    train_lora,
)

RANK_SWEEP_PATH = ROOT / "results" / "rank_sweep.json"
ABLATION_PATH = ROOT / "results" / "ablation.json"
RESULTS_PATH = ROOT / "results" / "failure_analysis.json"
UNDERPERFORM_PP = 0.5
N_EXAMPLES = 8


def _pp(acc: float) -> float:
    return 100.0 * acc


def summarize_underperforming(sweep: dict, ablation: dict | None) -> dict:
    runs = sorted(sweep["runs"], key=lambda r: r["rank"])
    best = max(runs, key=lambda r: r["accuracy"])
    under = []
    for row in runs:
        gap = _pp(best["accuracy"]) - _pp(row["accuracy"])
        item = {
            "rank": row["rank"],
            "target_modules": sweep["target_modules"],
            "accuracy": row["accuracy"],
            "accuracy_pp": _pp(row["accuracy"]),
            "gap_from_best_pp": gap,
            "lora_trainable_parameters": row["lora_trainable_parameters"],
            "underperforming": gap >= UNDERPERFORM_PP and row["rank"] != best["rank"],
            "note": (
                f">={UNDERPERFORM_PP} pp behind best"
                if gap >= UNDERPERFORM_PP and row["rank"] != best["rank"]
                else ("best LoRA" if row["rank"] == best["rank"] else f"{gap:.2f} pp behind best")
            ),
        }
        under.append(item)

    ablation_note = None
    if ablation is not None:
        arm_a = next(r for r in ablation["runs"] if r["arm"] == "A")
        arm_b = next(r for r in ablation["runs"] if r["arm"] == "B")
        ablation_note = {
            "matched_lora_parameters": ablation["matched_lora_parameters"],
            "arm_a_accuracy": arm_a["accuracy"],
            "arm_b_accuracy": arm_b["accuracy"],
            "accuracy_delta_A_minus_B_pp": ablation["accuracy_delta_A_minus_B_pp"],
            "note": (
                "Query-only r=16 underperforms matched-budget query+value r=8 "
                f"by {ablation['accuracy_delta_A_minus_B_pp']:.2f} pp on this seed."
            ),
        }

    return {
        "best_lora": {
            "rank": best["rank"],
            "accuracy": best["accuracy"],
            "lora_trainable_parameters": best["lora_trainable_parameters"],
        },
        "worst_lora": min(runs, key=lambda r: r["accuracy"]),
        "underperforming_configs": [u for u in under if u["underperforming"]],
        "all_rank_gaps": under,
        "ablation": ablation_note,
        "underperform_threshold_pp": UNDERPERFORM_PP,
    }


def _adapter_dir(rank: int, modules: list[str], learning_rate: float) -> Path:
    return default_output_dir(rank, learning_rate, "validation", modules, limited=False) / "adapter"


def _ensure_adapter(rank: int, modules: list[str], learning_rate: float, train_if_missing: bool) -> Path:
    path = _adapter_dir(rank, modules, learning_rate)
    if path.is_dir():
        print(f"using existing adapter {path}")
        return path
    if not train_if_missing:
        raise FileNotFoundError(
            f"Missing adapter at {path}. Re-run on Colab with --train-if-missing "
            "or train that config first."
        )
    print(f"training missing adapter rank={rank} modules={modules}")
    train_lora(
        learning_rate=learning_rate,
        rank=rank,
        target_modules=modules,
        eval_split="validation",
        purpose="experiment",
        force=False,
    )
    if not path.is_dir():
        raise FileNotFoundError(f"Training finished but adapter not found at {path}")
    return path


@torch.no_grad()
def collect_errors(rank: int, modules: list[str], adapter_dir: Path, n_examples: int) -> dict:
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
    base = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    model = PeftModel.from_pretrained(base, adapter_dir)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    raw = load_sst2()["validation"]
    enc = raw.map(
        lambda batch: tokenizer(batch["sentence"], truncation=True, max_length=MAX_LENGTH),
        batched=True,
    )
    keep = ["input_ids", "attention_mask", "label"]
    enc = enc.remove_columns([c for c in enc.column_names if c not in keep])
    enc = enc.rename_column("label", "labels")
    loader = DataLoader(
        enc,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=DataCollatorWithPadding(tokenizer),
    )

    preds = []
    labels = []
    probs = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        prob = torch.softmax(logits, dim=-1)
        pred = torch.argmax(prob, dim=-1)
        preds.append(pred.cpu().numpy())
        labels.append(batch["labels"].cpu().numpy())
        probs.append(prob.cpu().numpy())

    pred_arr = np.concatenate(preds)
    label_arr = np.concatenate(labels)
    prob_arr = np.concatenate(probs)
    accuracy = float((pred_arr == label_arr).mean())
    wrong = np.flatnonzero(pred_arr != label_arr)

    # Prefer high-confidence mistakes, then fill remaining slots by index order.
    conf = prob_arr[wrong, pred_arr[wrong]]
    order = wrong[np.argsort(-conf)]
    chosen = order[:n_examples]

    examples = []
    for idx in chosen:
        i = int(idx)
        examples.append(
            {
                "validation_index": i,
                "sentence": raw[i]["sentence"],
                "true_label": int(label_arr[i]),
                "true_label_name": LABEL_NAMES[int(label_arr[i])],
                "pred_label": int(pred_arr[i]),
                "pred_label_name": LABEL_NAMES[int(pred_arr[i])],
                "pred_confidence": float(prob_arr[i, pred_arr[i]]),
            }
        )

    return {
        "rank": rank,
        "target_modules": modules,
        "adapter_dir": str(adapter_dir),
        "eval_split": "validation",
        "eval_examples": int(len(raw)),
        "accuracy": accuracy,
        "n_errors": int(len(wrong)),
        "examples": examples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--with-errors",
        action="store_true",
        help="collect representative validation misclassifications from adapters",
    )
    parser.add_argument(
        "--train-if-missing",
        action="store_true",
        help="train a config when its adapter checkpoint is missing",
    )
    parser.add_argument(
        "--n-examples",
        type=int,
        default=N_EXAMPLES,
        help="misclassified examples to keep per config",
    )
    args = parser.parse_args()

    sweep = json.loads(RANK_SWEEP_PATH.read_text())
    ablation = json.loads(ABLATION_PATH.read_text()) if ABLATION_PATH.is_file() else None
    summary = {
        "method": "failure analysis for LoRA rank sweep / ablation",
        "single_seed": True,
        "seed": SEED,
        **summarize_underperforming(sweep, ablation),
        "representative_errors": [],
    }

    if args.with_errors:
        learning_rate = load_lora_learning_rate()
        configs = [
            {"rank": 8, "target_modules": ["query", "value"], "role": "best_lora"},
            {"rank": 1, "target_modules": ["query", "value"], "role": "weak_rank"},
        ]
        if ablation is not None:
            configs.append(
                {"rank": 16, "target_modules": ["query"], "role": "ablation_query_only"}
            )

        for cfg in configs:
            rank = cfg["rank"]
            modules = cfg["target_modules"]
            print(f"\n=== errors for {cfg['role']}: r={rank} modules={modules} ===")
            adapter = _ensure_adapter(rank, modules, learning_rate, args.train_if_missing)
            block = collect_errors(rank, modules, adapter, args.n_examples)
            block["role"] = cfg["role"]
            summary["representative_errors"].append(block)
            print(
                f"accuracy={block['accuracy']:.4f}  errors={block['n_errors']}  "
                f"kept={len(block['examples'])}"
            )

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nwrote {RESULTS_PATH}")
    print(f"underperforming ranks: {[u['rank'] for u in summary['underperforming_configs']]}")
    if args.with_errors:
        print(f"error blocks: {len(summary['representative_errors'])}")
    else:
        print("representative_errors empty (rerun with --with-errors on Colab)")


if __name__ == "__main__":
    main()
