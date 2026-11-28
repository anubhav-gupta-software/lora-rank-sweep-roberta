# Contributions

This document outlines the original contributions of this project,
the external resources and implementations used, and the experimental
methodology established in the project proposal.

## Project contributions

| Component | Origin | Project contribution |
| --- | --- | --- |
| Pretrained model | Hugging Face RoBERTa-base | Uses RoBERTa-base as a consistent starting point for all experiments. |
| LoRA | Hu et al.; Hugging Face PEFT | Conducts a systematic rank sweep across r ∈ {1, 2, 4, 8, 16, 32, 64} on RoBERTa-base using SST-2. |
| Training pipeline | Hugging Face Transformers and PEFT | Implements controlled experimental configurations, reproducible training, runtime measurement, peak GPU memory tracking, and structured result logging. |
| Evaluation | This project | Evaluates validation accuracy, trainable and total parameter counts, GPU memory consumption, training runtime, and parameter efficiency. |
| Placement ablation | This project | Compares query-and-value adaptation at r=8 against query-only adaptation at r=16 under an equal LoRA parameter budget. |
| Failure analysis | This project | Examines underperforming rank configurations and representative validation misclassifications. |

## Reference implementation

The original LoRA implementation by Microsoft serves as a reference
for the experimental methodology:

- Microsoft LoRA: https://github.com/microsoft/LoRA
- Hugging Face Transformers: https://github.com/huggingface/transformers
- Hugging Face PEFT: https://github.com/huggingface/peft

The published RoBERTa-base SST-2 LoRA configuration at rank 8 serves
as the reproduction reference for this project.

The training pipeline in this repository is implemented using Hugging
Face Transformers and PEFT rather than directly reusing Microsoft's
original training scripts. The experimental configurations, rank sweep,
evaluation pipeline, and analysis are developed for this project.

## Software dependencies

The following library versions are specified in `requirements.txt`
to support experimental reproducibility.

| Package | Version |
| --- | --- |
| datasets | 4.5.0 |
| numpy | 2.0.2 |
| torch | 2.8.0 (local environment) |
| transformers | 4.57.6 |
| peft | 0.17.1 |
| accelerate | 1.10.1 |
| huggingface-hub | 0.36.2 |
| matplotlib | 3.9.4 |

The local development environment uses PyTorch 2.8.0. Google Colab
uses its CUDA-enabled PyTorch installation while maintaining the
same specified versions for the remaining dependencies.

## Experimental configuration

The following experimental settings are maintained throughout the
main rank sweep to ensure consistent comparisons.

| Configuration | Value |
| --- | --- |
| Pretrained model | RoBERTa-base |
| Dataset | GLUE SST-2 |
| LoRA ranks | 1, 2, 4, 8, 16, 32, 64 |
| LoRA target modules | Query and value |
| LoRA alpha | 8 |
| LoRA dropout | 0 |
| Maximum sequence length | 128 |
| Batch size | 32 |
| Training epochs | 3 |
| Random seed | 42 |
| LoRA learning rate | 1e-3 |
| Full fine-tuning learning rate | 2e-5 |
| Development split | 2,000 examples |
| Official validation split | 872 examples |
| Target hardware | Google Colab Tesla T4 |
| Training precision | FP16 |

The LoRA learning rate was selected at rank 8 using the stratified
development split and subsequently held constant across all ranks.
The full fine-tuning learning rate was selected independently using
the same development split.

The official SST-2 validation split is reserved for final evaluation
and is not used for learning-rate selection.

## Project deliverables

The following deliverables were developed as part of this project:

- A fixed, stratified development split and reproducible training scripts.
- A systematic evaluation of seven LoRA rank configurations.
- A full fine-tuning baseline for comparison with LoRA.
- A placement ablation comparing adapter configurations under a matched LoRA parameter budget.
- An analysis of accuracy, parameter efficiency, GPU memory usage, and training runtime.
- A failure analysis examining underperforming rank configurations and representative validation errors.
- Structured experimental results stored as JSON files under `results/`.
- Experimental visualizations under `results/figures/` and summary tables in `results/tables.md`.

## Summary of original contributions

The primary contribution of this project is a controlled empirical
analysis of how LoRA rank affects classification performance and
computational efficiency on RoBERTa-base using SST-2.

Rather than introducing a new parameter-efficient fine-tuning method,
this project investigates the trade-offs between model accuracy,
trainable parameter count, GPU memory consumption, and training
runtime across different LoRA configurations.

The matched-parameter placement ablation further investigates whether
allocating the same LoRA parameter budget across different attention
projections influences classification performance.
