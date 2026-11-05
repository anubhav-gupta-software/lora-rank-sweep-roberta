"""Locked experiment settings chosen during the project.

The LoRA learning rate is empty until the development-split selection finishes.
Full fine-tuning keeps a separate learning rate, also selected later.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.data import ROOT

CONFIG_DIR = ROOT / "configs"
LORA_LR_PATH = CONFIG_DIR / "lora_learning_rate.json"
LORA_LR_SELECTION_PATH = CONFIG_DIR / "lora_lr_selection.json"
FULL_LR_PATH = CONFIG_DIR / "full_learning_rate.json"
FULL_LR_SELECTION_PATH = CONFIG_DIR / "full_lr_selection.json"
PAPER_LORA_LR = 5e-4
ROBERTA_SST2_FULL_LR = 1e-5


def load_lora_learning_rate() -> float:
    """Return the locked LoRA learning rate. Raises if selection is not done."""
    if not LORA_LR_PATH.is_file():
        raise FileNotFoundError(
            f"Locked LoRA learning rate not found at {LORA_LR_PATH}. "
            "Run scripts/select_lora_lr.py on the development split first."
        )
    payload = json.loads(LORA_LR_PATH.read_text())
    return float(payload["learning_rate"])


def save_lora_learning_rate(learning_rate: float, selection: dict) -> None:
    """Write the locked LoRA learning rate and the full selection table."""
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    locked = {
        "learning_rate": learning_rate,
        "rank_used_for_selection": selection["rank"],
        "eval_split": selection["eval_split"],
        "seed": selection["seed"],
        "candidates": selection["candidates"],
        "selection_rule": selection["selection_rule"],
        "chosen_from": "configs/lora_lr_selection.json",
    }
    LORA_LR_PATH.write_text(json.dumps(locked, indent=2) + "\n")
    LORA_LR_SELECTION_PATH.write_text(json.dumps(selection, indent=2) + "\n")


def load_full_learning_rate() -> float:
    """Return the locked full fine-tuning learning rate."""
    if not FULL_LR_PATH.is_file():
        raise FileNotFoundError(
            f"Locked full fine-tuning learning rate not found at {FULL_LR_PATH}. "
            "Run scripts/select_full_lr.py on the development split first."
        )
    payload = json.loads(FULL_LR_PATH.read_text())
    return float(payload["learning_rate"])


def save_full_learning_rate(learning_rate: float, selection: dict) -> None:
    """Write the locked full fine-tuning learning rate and selection table."""
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    locked = {
        "learning_rate": learning_rate,
        "eval_split": selection["eval_split"],
        "seed": selection["seed"],
        "candidates": selection["candidates"],
        "selection_rule": selection["selection_rule"],
        "chosen_from": "configs/full_lr_selection.json",
    }
    FULL_LR_PATH.write_text(json.dumps(locked, indent=2) + "\n")
    FULL_LR_SELECTION_PATH.write_text(json.dumps(selection, indent=2) + "\n")
