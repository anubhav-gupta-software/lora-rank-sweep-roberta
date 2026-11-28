# Limitations

The following limitations should be considered when interpreting the
experimental results. These are consistent with the scope and methodology
defined in the project proposal.

## Single-seed experiments

All experiments were conducted using a fixed random seed of **42**.
Therefore, the reported accuracy values represent single-seed observations
rather than averages across multiple runs. Confidence intervals and
variation across random seeds are not evaluated in this project.

## Fixed learning rate across LoRA ranks

The LoRA learning rate was selected using the development split at
**rank 8** and kept constant across all ranks. This follows the methodology
outlined in the proposal, where a common learning rate is used to study
the effect of rank while controlling other hyperparameters.

Since α is fixed at 8, the LoRA scaling factor (α/r) changes with rank.
As a result, the selected learning rate may not be optimal for every rank.
Independently tuning the learning rate for each rank would introduce
another experimental variable. A comprehensive rank and learning-rate
sweep is outside the scope of this project.

## Fixed alpha in the placement ablation

The placement ablation compares query-and-value adaptation at r=8
with query-only adaptation at r=16 while maintaining an equal number
of LoRA parameters.

However, since α remains fixed at 8, the scaling factors differ between
the two configurations (1.0 and 0.5, respectively). Although adapter
placement is the primary variable being investigated, this difference
in scaling may also influence the results.

## Hardware and computational constraints

The reported experiments were conducted using a Google Colab Tesla T4
GPU with FP16 mixed-precision training. Peak memory usage and training
time are specific to this hardware and experimental environment and may
differ on other systems.

Local Mac smoke tests were used only to verify functionality and are
not included in the reported experimental results.

## Development and validation splits

A stratified development split of 2,000 examples was created from the
original training dataset for learning-rate selection. The official
validation split of 872 examples was reserved for final evaluation.

This prevents direct hyperparameter tuning on the reported evaluation
metric. However, the development split is specific to this project,
and a different split could influence hyperparameter selection.

## Final checkpoint evaluation

Accuracy is measured after the final training step for each experiment.
No best-epoch checkpoint selection or early stopping based on validation
accuracy is performed. This ensures a consistent evaluation procedure,
although an earlier checkpoint may have achieved higher accuracy.

## Model and task scope

This study focuses exclusively on **RoBERTa-base** and the **GLUE SST-2**
sentiment classification task. The findings may not generalize to larger
models, generative language models, other classification tasks, or
other GLUE benchmarks without further experimentation.

## Dataset license

The standalone SST-2 dataset card on Hugging Face lists its license
as unknown. Accordingly, this project reports the dataset license
as unknown.
