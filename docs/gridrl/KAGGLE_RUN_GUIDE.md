# Phase 3 — Kaggle Dual-T4 Run Guide

This guide describes the Phase 3.1 two-GPU QLoRA SFT run in
`notebooks/kaggle/voltrl_phase3_sft.ipynb`. It assumes a free Kaggle GPU session and no paid
services.

## 1. Build and upload the source archive

From the repository root on the machine that has the source:

```bash
PYTHONPATH=src python scripts/gridrl/package_source.py \
  --output dist/voltrl_phase3_source.zip
```

The archive contains source, configs, scripts, tests, docs, the notebook and
`requirements-gridrl-sft.txt`. It excludes generated datasets, results, model weights,
adapters, checkpoints and caches.

Upload `dist/voltrl_phase3_source.zip` as a new **Kaggle dataset**. The notebook searches
`/kaggle/input/**/voltrl_phase3_source.zip` and extracts it to
`/kaggle/working/voltrl_src`.

## 2. Create the notebook session

1. Create a Kaggle notebook from `notebooks/kaggle/voltrl_phase3_sft.ipynb`, or import the
   notebook from the source archive.
2. Add the source ZIP dataset to the notebook.
3. In **Settings → Accelerator**, select **GPU T4 x2**. The preflight fails on one GPU.
4. Enable Internet if the model needs to be downloaded.
5. Do not enable TPU.

The trainer requires the target Kaggle stack:

```text
torch 2.11.0+cu130 / CUDA 13.0
transformers 5.20.2
peft 0.21.2
accelerate 1.15.0
bitsandbytes 0.50.2
```

Do not reinstall or downgrade `torch`. If a package import fails, inspect the installed
versions before changing anything; the notebook prints the relevant versions in the
preflight cell.

## 3. Run the smoke pipeline first

Open the notebook and keep the defaults:

```python
RUN_BASE_EVAL = True
RUN_FULL = False
OVERWRITE = False
OVERWRITE_EVALUATIONS = False
RESET_OUTPUTS = False
FULL_RESUME_FROM_CHECKPOINT = None
```

The notebook uses new `dual_smoke_v31` and `dual_full_v31` data/output directories so
pre-Phase-3.1 manifests and adapters cannot be reused. It reuses a completed run or
evaluation only after checking its objective/configuration, dataset manifest, model
revision and adapter path. This supports a kernel restart without repeating completed
smoke training. Set
`OVERWRITE_EVALUATIONS = True` to rebuild evaluation outputs without retraining.
Set `RESET_OUTPUTS = True` for a clean rerun; when `RUN_FULL = True`, this clears
both smoke and full output directories. Do not combine output reset with checkpoint
resume.

Run the cells in order:

1. Runtime dependency and accelerator preflight
2. Source archive verification and run switches
3. Hardware and NCCL preflight
4. Configuration and smoke dataset generation/audit
5. Model and quantisation configuration
6. Base-model evaluation
7. DDP smoke run through torchrun
8. SFT adapter evaluation
9. Base-vs-SFT comparison
10. Artefact listing

The smoke cell launches:

```text
torchrun --standalone --nnodes=1 --nproc-per-node=2
  scripts/gridrl/train_sft.py
  --config configs/gridrl/sft_dual_t4.yaml
  --mode smoke
  --dataset-dir /kaggle/working/voltrl_data/dual_smoke_v31
  --output-dir /kaggle/working/voltrl_artifacts/dual_smoke_v31
```

Two optimiser steps are requested. Each rank receives different examples from the same
logical stream. The effective global batch is 8 = micro-batch 1 × 2 GPUs × accumulation 4.

## 4. What the smoke run must prove

Check the streamed torchrun log and the artefacts. The run is not valid unless evidence
shows:

- torchrun started two processes and both exited zero
- `distributed.json`: world size 2, ranks 0 and 1, local ranks 0 and 1
- `distributed.json`: rank 0 on `cuda:0` and rank 1 on `cuda:1`, with the expected T4 name
- `lora_report.json`: nonzero trainable and frozen parameters
- `probe.json`: finite loss and finite, nonzero gradients
- `gradient_audit.json`: finite gradient norms during training
- `distributed.json`: at least one optimiser step on each rank
- `distributed.json`: `rank_first_batches_distinct: true`
- `distributed.json`: gradient checksums synchronised across ranks
- `distributed.json`: final LoRA checksums identical across ranks
- `parameter_delta.json`: nonzero L2 delta and at least one changed trainable parameter
- `adapter_reload.json`: `matches_in_memory_adapter: true` and
  `deterministic_reload: true`
- `distributed.json`: peak allocated and reserved VRAM reported separately for each rank
- `evaluation/base/*_summary.json` and `evaluation/sft/*_summary.json`: both splits present
- `evaluation/comparison.json`: rate and gap deltas for `test` and `ood_test`, including
  per-family metrics for feasible, boundary, capacity-infeasible and emissions-infeasible tasks

Smoke results are a pipeline check, not model-quality evidence.

## 5. Full run

Only after the fresh Phase 3.1 smoke run passes, set `RUN_FULL = True` and run the guarded
full cell. The notebook first generates/audits the full dataset, tokenizes all train and
validation examples, checks that both feasibility classes survived filtering, and prints
the computed class weights. It then evaluates the base model and trains. Or launch manually:

```bash
torchrun --standalone --nnodes=1 --nproc-per-node=2 \
  scripts/gridrl/train_sft.py \
  --config configs/gridrl/sft_dual_t4.yaml --mode full \
  --project-root /kaggle/working/voltrl_src \
  --dataset-dir /kaggle/working/voltrl_data/dual_full_v31 \
  --output-dir /kaggle/working/voltrl_artifacts/dual_full_v31 \
  --overwrite
```

Full mode uses:

- 2000 train / 250 validation / 500 test / 500 OOD records
- 2 epochs
- micro-batch 1, gradient accumulation 4, world size 2
- max prompt 520 / completion 128 / maximum sequence length 680
- class-balanced per-example completion cross-entropy, with inverse-frequency weights
- training split has 30% infeasible capacity/emissions tasks; validation, test and OOD
  retain the configured natural distributions
- LoRA r=8, alpha=16, dropout=0.05
- FP16 compute, 4-bit NF4 double quantisation
- gradient checkpointing

Expect the end-to-end full cell to take a substantial session. The base-model evaluation
runs first and generates 500 test plus 500 OOD responses on one GPU; training then uses
both GPUs; SFT evaluation generates another 1,000 responses. Training and evaluation
have different progress displays. Actual time depends on model download speed, sequence
lengths and node contention.

## 6. Resume after a disconnect

Checkpoints are written under:

```text
/kaggle/working/voltrl_artifacts/dual_full_v31/checkpoints/checkpoint-*
```

In the notebook setup cell, set:

```python
FULL_RESUME_FROM_CHECKPOINT = "auto"
```

Then rerun the notebook from the beginning without setting `RESET_OUTPUTS = True`.
The notebook revalidates and reuses the completed smoke run, reuses completed evaluation
outputs where their provenance still matches, and passes the resume request to the
two-process launcher. Alternatively, set `training.resume_from_checkpoint: "auto"` in
the experiment YAML or pass `--resume-from-checkpoint auto` / an explicit path to
`train_sft.py`. Every rank resolves the same checkpoint before loading the model.
A completed full run is reused rather than resumed; use `OVERWRITE = True` for a
deliberate fresh training run.

## 7. Inspect and export artefacts

The notebook lists every artefact under `/kaggle/working/voltrl_artifacts/dual_smoke_v31/`.
At minimum, download or save:

- `run_complete.json`, `distributed.json`
- `hardware.json`, `environment.json`, `config.json`
- `data_stats.json`, `dataset_audit.json`
- `lora_report.json`, `probe.json`, `gradient_audit.json`, `parameter_delta.json`
- `adapter_files.json`, `adapter_reload.json`, `vram.json`
- `launch.json`, `launch.log`
- `adapter/` (LoRA adapter and tokenizer)
- `evaluation/base/`, `evaluation/sft/`, `evaluation/comparison.json`

Do not commit adapters, checkpoints, generated datasets or evaluation artefacts to git.

## 8. Troubleshooting

### `HardwareError: expected exactly 2 visible GPUs`

The session is not on **GPU T4 x2**. Switch the accelerator and restart the session. Do not
disable the check to make a single-GPU run look distributed.

### `HardwareError: ... not a Tesla T4`

The assigned GPUs are not T4s. Select **GPU T4 x2**; do not relax the check.

### `HardwareError: NCCL is unavailable`

The PyTorch build cannot use NCCL. Reuse Kaggle's CUDA-enabled PyTorch image; do not switch
to Gloo and call it DDP validation.

### `WORLD_SIZE=2 ... found 1`

The script was started with plain `python` instead of torchrun. Use the notebook launch
cell or the `torchrun --nproc-per-node=2` command above.

### torchrun exits nonzero

The launcher streams the worker log, writes `launch.log`, records the return code in
`launch.json`, and raises rather than returning a partial result. Read the first traceback
in the worker log; rank-specific errors include the failing rank.

### CUDA out of memory

Each T4 holds one complete 4-bit replica plus activations. If a full run OOMs:

- keep micro-batch 1 and gradient accumulation 4 with world size 2
- do not lower the 520 / 128 / 680 token budgets without rerunning the full tokenization
  preflight and checking class counts and filtered fractions
- reduce `max_prompt_tokens`/`max_completion_tokens` only with a documented data-policy
  change
- restart the session to clear the CUDA cache
- do not switch to BF16, model sharding or DeepSpeed in this phase

### `assistant formatting is not a prefix of the full chat`

The tokenizer/chat-template version produced a prompt that is not a token prefix of the
full conversation. The pipeline fails rather than guessing. Re-check the Kaggle
`transformers`/`tokenizers` versions and the Qwen chat template.

### `refusing to overwrite existing artefact`

Set `OVERWRITE = True` for a deliberate rerun or use a fresh output directory. This guard
prevents a partial run from being mistaken for a complete one.

### `dataset leakage audit failed`

Generated data contains duplicate IDs, cross-split duplicates or a train/OOD overlap. Do
not train on it. Regenerate with the configured seed and inspect `dataset_audit.json`.

### `filtered fraction ... exceeds`

Too many examples exceed the token budget. Inspect `data_stats.json`. Raise budgets only
if the context window and T4 memory allow it, and document the change. Never truncate
targets silently.

## 9. Claim policy

- CPU tests with mocked torch do not prove NCCL, DDP or T4 behaviour.
- Smoke mode passing means the two-process Phase 3.1 pipeline ran end to end on that Kaggle
  session; it is not evidence that SFT improves quality.
- A full-run claim requires the full dataset and schedule to complete, with the artefacts
  above available for inspection.
- Report base and SFT metrics separately for `test` and `ood_test`. Do not average them
  into one headline number without also showing both.
- If the run did not happen, say so.
