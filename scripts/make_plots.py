"""Build proposal plots and markdown tables from committed result JSON.

Writes:
  results/figures/rank_accuracy.png
  results/figures/params_accuracy.png
  results/figures/memory_time.png
  results/figures/ablation.png
  results/tables.md
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RANK_SWEEP_PATH = ROOT / "results" / "rank_sweep.json"
FULL_PATH = ROOT / "results" / "full_finetune.json"
ABLATION_PATH = ROOT / "results" / "ablation.json"
FIG_DIR = ROOT / "results" / "figures"
TABLES_PATH = ROOT / "results" / "tables.md"


def _gb(n: int | None) -> float:
    if n is None:
        return float("nan")
    return n / 1024**3


def _load():
    sweep = json.loads(RANK_SWEEP_PATH.read_text())
    full = json.loads(FULL_PATH.read_text()) if FULL_PATH.is_file() else None
    ablation = json.loads(ABLATION_PATH.read_text()) if ABLATION_PATH.is_file() else None
    return sweep, full, ablation


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )


def plot_rank_accuracy(runs: list[dict], full: dict | None) -> Path:
    ranks = [r["rank"] for r in runs]
    acc = [100.0 * r["accuracy"] for r in runs]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(ranks, acc, marker="o", color="#0F766E", linewidth=2, label="LoRA (Q+V)")
    best = max(runs, key=lambda r: r["accuracy"])
    ax.scatter([best["rank"]], [100.0 * best["accuracy"]], color="#F59E0B", s=80, zorder=5, label=f"best r={best['rank']}")
    if full is not None:
        ft = 100.0 * full["run"]["accuracy"]
        ax.axhline(ft, color="#64748B", linestyle="--", linewidth=1.5, label=f"full FT ({ft:.2f}%)")
    ax.set_xlabel("LoRA rank")
    ax.set_ylabel("Official validation accuracy (%)")
    ax.set_title("SST-2 validation accuracy vs LoRA rank")
    ax.set_xticks(ranks)
    ax.legend(frameon=False)
    fig.tight_layout()
    out = FIG_DIR / "rank_accuracy.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_params_accuracy(runs: list[dict]) -> Path:
    xs = [r["lora_trainable_parameters"] for r in runs]
    ys = [100.0 * r["accuracy"] for r in runs]
    labels = [str(r["rank"]) for r in runs]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(xs, ys, marker="o", color="#0F766E", linewidth=2)
    for x, y, lab in zip(xs, ys, labels):
        ax.annotate(f"r={lab}", (x, y), textcoords="offset points", xytext=(6, 4), fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("LoRA-only trainable parameters (log scale)")
    ax.set_ylabel("Official validation accuracy (%)")
    ax.set_title("Rank-efficiency: LoRA params vs accuracy")
    fig.tight_layout()
    out = FIG_DIR / "params_accuracy.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_cost(runs: list[dict], full: dict | None) -> Path:
    ranks = [r["rank"] for r in runs]
    mem = [_gb(r["peak_allocated_gpu_memory_bytes"]) for r in runs]
    secs = [r["train_runtime_seconds"] / 60.0 for r in runs]
    fig, ax1 = plt.subplots(figsize=(7.2, 4.4))
    ax1.plot(ranks, mem, marker="o", color="#0F766E", label="LoRA peak GPU (GB)")
    ax1.set_xlabel("LoRA rank")
    ax1.set_ylabel("Peak allocated GPU memory (GB)", color="#0F766E")
    ax1.set_xticks(ranks)
    ax2 = ax1.twinx()
    ax2.plot(ranks, secs, marker="s", color="#F59E0B", label="LoRA time (min)")
    ax2.set_ylabel("Wall-clock training time (min)", color="#F59E0B")
    if full is not None:
        fr = full["run"]
        ax1.axhline(_gb(fr["peak_allocated_gpu_memory_bytes"]), color="#0F766E", linestyle="--", alpha=0.5)
        ax2.axhline(fr["train_runtime_seconds"] / 60.0, color="#F59E0B", linestyle="--", alpha=0.5)
    ax1.set_title("Cost side: peak memory and training time vs rank")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, frameon=False, loc="upper left")
    fig.tight_layout()
    out = FIG_DIR / "memory_time.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_ablation(ablation: dict) -> Path:
    runs = ablation["runs"]
    labels = [f"{r['arm']}: {r['label']}\nr={r['rank']}" for r in runs]
    acc = [100.0 * r["accuracy"] for r in runs]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    colors = ["#0F766E", "#F59E0B"]
    ax.bar(labels, acc, color=colors[: len(acc)])
    ax.set_ylabel("Official validation accuracy (%)")
    ax.set_title("Placement ablation at matched LoRA budget (294,912 params)")
    for i, v in enumerate(acc):
        ax.text(i, v + 0.05, f"{v:.2f}%", ha="center", fontsize=10)
    fig.tight_layout()
    out = FIG_DIR / "ablation.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def write_tables(runs: list[dict], full: dict | None, ablation: dict | None) -> Path:
    lines = [
        "# Result tables",
        "",
        "Generated by `scripts/make_plots.py` from committed JSON under `results/`.",
        "",
        "## LoRA rank sweep (official validation)",
        "",
        "| Rank | Val acc | LoRA params | Total trainable | Seconds | Peak GB |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in runs:
        lines.append(
            f"| {r['rank']} | {r['accuracy']:.4f} | {r['lora_trainable_parameters']:,} | "
            f"{r['total_trainable_parameters']:,} | {r['train_runtime_seconds']:.1f} | "
            f"{_gb(r['peak_allocated_gpu_memory_bytes']):.3f} |"
        )

    best = max(runs, key=lambda r: r["accuracy"])
    a16 = next(r for r in runs if r["rank"] == 16)
    a64 = next(r for r in runs if r["rank"] == 64)
    gain_pp = 100.0 * (a64["accuracy"] - a16["accuracy"])
    flat = gain_pp < 0.5
    lines += [
        "",
        f"- Best LoRA: **r={best['rank']}** at **{100.0 * best['accuracy']:.2f}%**",
        f"- Flatness r16→r64: **{gain_pp:.2f} pp** "
        f"({'flat' if flat else 'not flat'} by the proposal <0.5 pp rule)",
        "- Classification head is trainable in every LoRA run (~592,130 params) and is excluded from the LoRA-only efficiency plot.",
        "",
    ]

    if full is not None:
        fr = full["run"]
        lines += [
            "## Full fine-tuning baseline",
            "",
            "| Val acc | Trainable params | Seconds | Peak GB |",
            "| ---: | ---: | ---: | ---: |",
            f"| {fr['accuracy']:.4f} | {fr['total_trainable_parameters']:,} | "
            f"{fr['train_runtime_seconds']:.1f} | {_gb(fr['peak_allocated_gpu_memory_bytes']):.3f} |",
            "",
        ]

    if ablation is not None:
        lines += [
            "## Placement ablation (matched 294,912 LoRA params)",
            "",
            "| Arm | Modules | Rank | Val acc | Source |",
            "| --- | --- | ---: | ---: | --- |",
        ]
        for r in ablation["runs"]:
            lines.append(
                f"| {r['arm']} | {r['label']} | {r['rank']} | {r['accuracy']:.4f} | {r['source']} |"
            )
        lines += [
            "",
            f"- A − B = **{ablation['accuracy_delta_A_minus_B_pp']:+.2f} pp**",
            "",
        ]

    TABLES_PATH.write_text("\n".join(lines) + "\n")
    return TABLES_PATH


def main() -> None:
    if not RANK_SWEEP_PATH.is_file():
        raise FileNotFoundError(f"Missing {RANK_SWEEP_PATH}")
    sweep, full, ablation = _load()
    runs = sorted(sweep["runs"], key=lambda r: r["rank"])
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _style()

    paths = [
        plot_rank_accuracy(runs, full),
        plot_params_accuracy(runs),
        plot_cost(runs, full),
    ]
    if ablation is not None:
        paths.append(plot_ablation(ablation))
    tables = write_tables(runs, full, ablation)

    print("wrote:")
    for p in paths:
        print(f"  {p}")
    print(f"  {tables}")


if __name__ == "__main__":
    main()
