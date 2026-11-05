"""One LoRA training run of RoBERTa-base on SST-2.

The learning rate is always passed in. This module does not choose one.
The default evaluation split is the development holdout. The official
validation split is used only when the caller asks for it.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

from src.data import ROOT, apply_split, load_sst2

MODEL_NAME = "roberta-base"
LORA_ALPHA = 8
LORA_DROPOUT = 0.0
DEFAULT_TARGET_MODULES = ("query", "value")
MAX_LENGTH = 128
BATCH_SIZE = 32
EPOCHS = 3
SEED = 42
WEIGHT_DECAY = 0.1
WARMUP_RATIO = 0.06
LR_SCHEDULER = "linear"
MAX_GRAD_NORM = 1.0
HIDDEN_SIZE = 768
NUM_LAYERS = 12


class PeakMemoryCallback(TrainerCallback):
    """Record CUDA peak allocated memory over the training loop."""

    def __init__(self) -> None:
        self.peak_allocated_bytes: int | None = None

    def on_train_begin(self, args, state, control, **kwargs):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def on_train_end(self, args, state, control, **kwargs):
        if torch.cuda.is_available():
            self.peak_allocated_bytes = int(torch.cuda.max_memory_allocated())


def expected_lora_parameters(rank: int, target_modules: list[str]) -> int:
    """Trainable LoRA weights for 768-d query/value-style projections."""
    weights_per_matrix = 2 * HIDDEN_SIZE * rank
    return NUM_LAYERS * len(target_modules) * weights_per_matrix


def parameter_counts(model, rank: int, target_modules: list[str]) -> dict[str, int]:
    """Split trainable weights into LoRA matrices and the classification head."""
    lora = 0
    head = 0
    unexpected = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "lora_" in name:
            lora += param.numel()
        elif "classifier" in name or "score" in name:
            head += param.numel()
        else:
            unexpected.append(name)
    if unexpected:
        raise RuntimeError("Unexpected trainable parameters: " + ", ".join(unexpected))
    expected = expected_lora_parameters(rank, target_modules)
    if lora != expected:
        raise RuntimeError(f"LoRA parameter count is {lora}, expected {expected}")
    return {
        "lora_trainable_parameters": int(lora),
        "classification_head_parameters": int(head),
        "total_trainable_parameters": int(lora + head),
    }


def prepare_split(eval_split: str, max_train_samples: int | None, max_eval_samples: int | None):
    """Load SST-2 and return tokenized train and eval datasets plus the tokenizer."""
    if eval_split not in {"dev", "validation"}:
        raise ValueError(f"eval_split must be 'dev' or 'validation', got {eval_split}")
    dataset = load_sst2()
    train, dev = apply_split(dataset)
    eval_dataset = dev if eval_split == "dev" else dataset["validation"]
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize(batch):
        return tokenizer(batch["sentence"], truncation=True, max_length=MAX_LENGTH)

    def encode(split: Dataset, limit: int | None) -> Dataset:
        if limit is not None:
            split = split.select(range(min(limit, len(split))))
        drop = [name for name in ("sentence", "idx") if name in split.column_names]
        encoded = split.map(tokenize, batched=True, remove_columns=drop)
        if "label" in encoded.column_names:
            encoded = encoded.rename_column("label", "labels")
        return encoded

    return encode(train, max_train_samples), encode(eval_dataset, max_eval_samples), tokenizer


def build_model(rank: int, target_modules: list[str]):
    """Freeze RoBERTa-base and add LoRA on the requested attention projections."""
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=rank,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=target_modules,
        bias="none",
    )
    return get_peft_model(model, config)


def device_info() -> dict:
    if torch.cuda.is_available():
        return {"device": "cuda", "gpu": torch.cuda.get_device_name(0)}
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return {"device": "mps", "gpu": None}
    return {"device": "cpu", "gpu": None}


def git_info() -> dict:
    """Record the commit. A missing git history is logged as null, not invented."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit = None
    try:
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        )
        dirty = bool(status.strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        dirty = None
    return {"git_commit": commit, "git_dirty": dirty}


def library_versions() -> dict[str, str]:
    import datasets
    import peft
    import transformers

    return {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "datasets": datasets.__version__,
        "numpy": np.__version__,
    }


def compute_metrics(eval_pred) -> dict[str, float]:
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {"accuracy": float((predictions == labels).mean())}


def default_output_dir(
    rank: int,
    learning_rate: float,
    eval_split: str,
    target_modules: list[str],
    limited: bool,
    purpose: str = "experiment",
) -> Path:
    learning_rate_text = f"{learning_rate:.0e}".replace("e-0", "e-").replace("e+0", "e+")
    targets = "+".join(target_modules)
    name = f"lora-r{rank}-{targets}-lr{learning_rate_text}-{eval_split}"
    if limited:
        name = f"debug-{name}"
    if purpose == "lr_selection":
        return ROOT / "outputs" / "lr_selection" / name
    return ROOT / "outputs" / name


def train_lora(
    learning_rate: float,
    rank: int = 8,
    target_modules: list[str] | None = None,
    eval_split: str = "dev",
    epochs: int = EPOCHS,
    max_steps: int = -1,
    max_train_samples: int | None = None,
    max_eval_samples: int | None = None,
    output_dir: Path | None = None,
    fp16: bool | None = None,
    seed: int = SEED,
    force: bool = False,
    purpose: str = "experiment",
) -> dict:
    """Train one LoRA run and write ``results.json`` plus the adapter checkpoint.

    ``purpose="experiment"`` marks a run for the main result table when it is
    not a truncated smoke test. ``purpose="lr_selection"`` is tuning only.
    """
    if purpose not in {"experiment", "lr_selection"}:
        raise ValueError(f"purpose must be 'experiment' or 'lr_selection', got {purpose}")
    if target_modules is None:
        target_modules = list(DEFAULT_TARGET_MODULES)
    limited = max_steps > 0 or max_train_samples is not None or max_eval_samples is not None
    if output_dir is None:
        output_dir = default_output_dir(
            rank, learning_rate, eval_split, target_modules, limited, purpose=purpose
        )
    output_dir = Path(output_dir)
    results_path = output_dir / "results.json"
    if results_path.exists():
        if not force:
            raise FileExistsError(f"Results already exist at {results_path}. Pass --force to overwrite.")
        results_path.unlink()

    if fp16 is None:
        fp16 = torch.cuda.is_available()
    set_seed(seed)

    train_dataset, eval_dataset, tokenizer = prepare_split(eval_split, max_train_samples, max_eval_samples)
    model = build_model(rank, target_modules)
    counts = parameter_counts(model, rank, target_modules)
    memory = PeakMemoryCallback()

    args = TrainingArguments(
        output_dir=str(output_dir / "trainer"),
        num_train_epochs=epochs,
        max_steps=max_steps,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=learning_rate,
        weight_decay=WEIGHT_DECAY,
        warmup_ratio=WARMUP_RATIO,
        lr_scheduler_type=LR_SCHEDULER,
        optim="adamw_torch",
        max_grad_norm=MAX_GRAD_NORM,
        seed=seed,
        data_seed=seed,
        fp16=fp16,
        eval_strategy="no",
        save_strategy="no",
        logging_strategy="steps",
        logging_steps=50,
        report_to="none",
        dataloader_num_workers=0,
        dataloader_pin_memory=torch.cuda.is_available(),
        overwrite_output_dir=True,
        remove_unused_columns=True,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[memory],
    )

    started = time.perf_counter()
    trainer.train()
    train_runtime_seconds = time.perf_counter() - started
    metrics = trainer.evaluate()

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir / "adapter")
    tokenizer.save_pretrained(output_dir / "adapter")

    results = {
        "reported": purpose == "experiment" and not limited,
        "purpose": purpose,
        "config": {
            "model": MODEL_NAME,
            "rank": rank,
            "lora_alpha": LORA_ALPHA,
            "lora_dropout": LORA_DROPOUT,
            "target_modules": target_modules,
            "max_length": MAX_LENGTH,
            "batch_size": BATCH_SIZE,
            "epochs": epochs,
            "max_steps": max_steps,
            "max_train_samples": max_train_samples,
            "max_eval_samples": max_eval_samples,
            "learning_rate": learning_rate,
            "weight_decay": WEIGHT_DECAY,
            "warmup_ratio": WARMUP_RATIO,
            "lr_scheduler": LR_SCHEDULER,
            "optimizer": "adamw_torch",
            "max_grad_norm": MAX_GRAD_NORM,
            "seed": seed,
            "fp16": fp16,
            "eval_split": eval_split,
            "padding": "dynamic",
        },
        **counts,
        "accuracy": metrics["eval_accuracy"],
        "eval_loss": metrics["eval_loss"],
        "eval_examples": int(len(eval_dataset)),
        "train_examples": int(len(train_dataset)),
        "train_runtime_seconds": train_runtime_seconds,
        "peak_allocated_gpu_memory_bytes": memory.peak_allocated_bytes,
        **device_info(),
        **git_info(),
        "library_versions": library_versions(),
        "output_dir": str(output_dir),
    }
    results_path.write_text(json.dumps(results, indent=2) + "\n")
    return results
