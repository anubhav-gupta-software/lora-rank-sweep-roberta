"""Verify committed result JSON against the headline numbers used in the README/report."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    sweep = json.loads((ROOT / "results" / "rank_sweep.json").read_text())
    runs = {int(r["rank"]): r for r in sweep["runs"]}
    best = max(sweep["runs"], key=lambda r: r["accuracy"])
    full = json.loads((ROOT / "results" / "full_finetune.json").read_text())
    ablation = json.loads((ROOT / "results" / "ablation.json").read_text())
    failure = json.loads((ROOT / "results" / "failure_analysis.json").read_text())
    errors: list[str] = []

    def expect(name: str, got, want, tol: float = 1e-12) -> None:
        if isinstance(want, float):
            if abs(float(got) - want) > tol:
                errors.append(f"{name}: got {got}, expected {want}")
        elif got != want:
            errors.append(f"{name}: got {got}, expected {want}")

    expect("best rank", best["rank"], 8)
    expect("best accuracy", best["accuracy"], 0.9495412844036697)
    expect("r8 lora params", runs[8]["lora_trainable_parameters"], 294912)
    expect("r1 lora params", runs[1]["lora_trainable_parameters"], 36864)
    expect("r64 lora params", runs[64]["lora_trainable_parameters"], 2359296)
    expect("full FT accuracy", full["run"]["accuracy"], 0.9461009174311926)
    expect("full FT trainable", full["run"]["total_trainable_parameters"], 124647170)
    expect("locked sweep LR", sweep["learning_rate"], 0.001)
    expect("locked full LR", full["learning_rate"], 2e-5)

    gain_pp = 100.0 * (runs[64]["accuracy"] - runs[16]["accuracy"])
    if not (0.57 <= gain_pp < 0.59):
        errors.append(f"flatness gain_pp: got {gain_pp}, expected ~0.57–0.58")

    expect("ablation matched params", ablation["matched_lora_parameters"], 294912)
    for run in ablation["runs"]:
        expect(f"arm {run['arm']} params", run["lora_trainable_parameters"], 294912)
    expect("ablation A acc", ablation["runs"][0]["accuracy"], 0.9495412844036697)
    expect("ablation B acc", ablation["runs"][1]["accuracy"], 0.930045871559633)
    expect("failure best rank", failure["best_lora"]["rank"], 8)
    expect("failure has error blocks", len(failure["representative_errors"]) >= 3, True)

    if errors:
        print("VERIFY FAILED")
        for err in errors:
            print(" -", err)
        sys.exit(1)

    print("VERIFY OK")
    print(f"best LoRA r={best['rank']} acc={best['accuracy']:.4f}")
    print(f"full FT acc={full['run']['accuracy']:.4f}")
    print(f"ablation A-B = {ablation['accuracy_delta_A_minus_B_pp']:+.2f} pp")
    print(f"flatness r16→r64 = {gain_pp:.2f} pp")


if __name__ == "__main__":
    main()
