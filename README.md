# Where Does the LoRA Rank Curve Flatten?

LoRA rank sweep on `roberta-base` for GLUE SST-2: accuracy, parameters, peak GPU memory, and wall-clock time for `r ∈ {1,2,4,8,16,32,64}`, plus a full fine-tuning baseline and a matched-budget placement ablation.

CIS 4930 Generative AI · University of South Florida · single-seed (**42**)

## Headline results (seed 42, Tesla T4)

| Setting | Val accuracy | Params | Peak GPU |
| --- | ---: | ---: | ---: |
| Best LoRA (r=8, Q+V) | **94.95%** | 294,912 LoRA | ~1.27 GB |
| Full fine-tuning | **94.61%** | 124,647,170 | ~2.43 GB |
| Ablation Q-only (r=16) | **93.00%** | 294,912 LoRA | ~1.23 GB |

- Flatness rule (proposal): r=16 → r=64 gains **0.57 pp** → not flat by the &lt;0.5 pp rule; best accuracy is still **r=8**.
- Placement ablation at matched budget: Q+V r=8 beats Q-only r=16 by **+1.95 pp**.

Committed JSON under `results/` is the source of truth for every reported number.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1) Confirm committed headline numbers (no GPU required)
python scripts/verify_numbers.py

# 2) Smoke test: tiny LoRA run, <10 minutes on one GPU/CPU
python scripts/smoke_test.py
```

- `verify_numbers.py` checks that `results/*.json` match the README/report headlines.
- `smoke_test.py` runs the training pipeline end to end on a tiny subset (`reported: false`).
- Full T4 experiments are **not** re-run by these commands; use the notebooks below only if you need to regenerate them.

## Repository layout

| Path | Role |
| --- | --- |
| `src/` | Data split, LoRA training, full FT training, locked-LR helpers |
| `scripts/` | Split, LR selection, sweep, full FT, ablation, failure analysis, plots, smoke, verify |
| `configs/` | Locked learning rates and selection tables |
| `data/splits/` | Fixed stratified development holdout indices |
| `results/` | Committed experiment JSON, tables, figures |
| `*.ipynb` | Colab entry points for full GPU runs |
| `LIMITATIONS.md` | Scope and interpretation constraints |
| `CONTRIBUTIONS.md` | Sources, pins, and what this project changes |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Colab notebooks install the non-torch pins themselves and use Colab’s CUDA torch. Local `torch==2.8.0` in `requirements.txt` is the Mac pin.

## Full experiment runbook (Colab T4)

Reported GPU experiments were run on **Google Colab Tesla T4** with fp16. Upload `src/`, `scripts/`, `configs/`, `data/splits/`, and any needed `results/*.json`, then open the matching notebook and **Run all**.

| Step | Notebook / command | Output |
| --- | --- | --- |
| Smoke | `smoke_test.ipynb` or `python scripts/smoke_test.py` | debug run (`reported: false`) |
| LoRA LR selection | `select_lora_lr.ipynb` | `configs/lora_learning_rate.json` |
| Rank sweep | `run_rank_sweep.ipynb` | `results/rank_sweep.json` |
| Full FT | `run_full_finetune.ipynb` | `results/full_finetune.json` |
| Ablation | `run_ablation.ipynb` | `results/ablation.json` |
| Failure analysis | `analyze_failures.ipynb` | `results/failure_analysis.json` |

```bash
python scripts/make_split.py          # already committed under data/splits/
python scripts/select_lora_lr.py
python scripts/run_rank_sweep.py
python scripts/run_full_finetune.py
python scripts/run_ablation.py
python scripts/analyze_failures.py --with-errors --train-if-missing
python scripts/make_plots.py
python scripts/verify_numbers.py
```

Adapter checkpoints under `outputs/` are gitignored.

## Method in brief

- Model: `roberta-base`; LoRA on query+value (main sweep); α=8; seq len 128; batch 32; 3 epochs; seed 42
- Development holdout: stratified **2,000** examples from train (LR selection only)
- Official validation: **872** examples (final metrics only)
- Locked LoRA LR: **1e-3**; locked full FT LR: **2e-5**
- Ablation: Q+V r=8 vs Q-only r=16 at **294,912** LoRA params

## Docs

- Contribution table and pins: [`CONTRIBUTIONS.md`](CONTRIBUTIONS.md)
- How to read the numbers: [`LIMITATIONS.md`](LIMITATIONS.md)
- Result tables: [`results/tables.md`](results/tables.md)
