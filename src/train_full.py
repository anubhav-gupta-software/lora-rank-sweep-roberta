"""Full fine-tuning of RoBERTa-base on SST-2.

Same data, preprocessing, epochs, seed, and evaluation protocol as the LoRA
runs. The learning rate is always passed in. This module does not choose one.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from transformers import (
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from src.data import ROOT
from src.train import (
    BATCH_SIZE,
    EPOCHS,
    LR_SCHEDULER,
    MAX_GRAD_NORM,
    MAX_LENGTH,
    MODEL_NAME,
    SEED,
    WARMUP_RATIO,
    WEIGHT_DECAY,
    PeakMemoryCallback,
    compute_metrics,
    device_info,
    git_info,
    library_versions,
    prepare_split,
)


def full_parameter_counts(model) -> dict[str, int]:
    """Count trainable and total parameters for a full fine-tuning run."""
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    total = sum(param.numel() for param in model.parameters())
    if trainable != total:
        raise RuntimeError(
            f"Full fine-tuning should train every parameter; got {trainable} trainable of {total}"
        )
    return {
        "lora_trainable_parameters": 0,
        "classification_head_parameters": None,
        "total_trainable_parameters": int(trainable),
        "total_model_parameters": int(total),
    }


def default_full_output_dir(
    learning_rate: float,
    eval_split: str,
    limited: bool,
    purpose: str,
    batch_size: int,
    grad_accum: int,
) -> Path:
    learning_rate_text = f"{learning_rate:.0e}".replace("e-0", "e-").replace("e+0", "e+")
    name = f"full-lr{learning_rate_text}-bs{batch_size}x{grad_accum}-{eval_split}"
    if limited:
        name = f"debug-{name}"
    if purpose == "lr_selection":
        return ROOT / "outputs" / "lr_selection" / name
    return ROOT / "outputs" / name


def train_full(
    learning_rate: float,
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
    per_device_batch_size: int = BATCH_SIZE,
    gradient_accumulation_steps: int = 1,
) -> dict:
    """Train one full fine-tuning run and write ``results.json``.

    If the default batch size 32 does not fit on the T4, drop
    ``per_device_batch_size`` and raise ``gradient_accumulation_steps`` so the
    effective batch size stays 32.
    """
    if purpose not in {"experiment", "lr_selection"}:
        raise ValueError(f"purpose must be 'experiment' or 'lr_selection', got {purpose}")
    effective_batch = per_device_batch_size * gradient_accumulation_steps
    if effective_batch != BATCH_SIZE:
        raise ValueError(
            f"effective batch size must stay {BATCH_SIZE}, got "
            f"{per_device_batch_size} x {gradient_accumulation_steps} = {effective_batch}"
        )

    limited = max_steps > 0 or max_train_samples is not None or max_eval_samples is not None
    if output_dir is None:
        output_dir = default_full_output_dir(
            learning_rate,
            eval_split,
            limited,
            purpose,
            per_device_batch_size,
            gradient_accumulation_steps,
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
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    counts = full_parameter_counts(model)
    memory = PeakMemoryCallback()

    args = TrainingArguments(
        output_dir=str(output_dir / "trainer"),
        num_train_epochs=epochs,
        max_steps=max_steps,
        per_device_train_batch_size=per_device_batch_size,
        per_device_eval_batch_size=per_device_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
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
    model.save_pretrained(output_dir / "model")
    tokenizer.save_pretrained(output_dir / "model")

    results = {
        "reported": purpose == "experiment" and not limited,
        "purpose": purpose,
        "method": "full_finetune",
        "config": {
            "model": MODEL_NAME,
            "max_length": MAX_LENGTH,
            "per_device_batch_size": per_device_batch_size,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "effective_batch_size": effective_batch,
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
