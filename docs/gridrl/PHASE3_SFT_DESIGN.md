# Phase 3 — QLoRA Supervised Fine-Tuning Design

Phase 3 adds parameter-efficient supervised fine-tuning on top of the verified Phase 2
environment. It does not add a new task, reward, parser, solver or validator. The training
target is the Phase 2 canonical JSON answer, and every evaluation response is scored by the
Phase 2 independent validator.

The project is now called **PostRL**; the Python package remains `gridrl` and Kaggle
artefact paths remain under `voltrl_*` for compatibility with the run guide.

## Scope and non-goals

In scope:

- completion-only QLoRA SFT for `Qwen/Qwen2.5-1.5B-Instruct`
- genuine two-process NCCL DDP on two NVIDIA Tesla T4 16 GB GPUs
- one complete 4-bit NF4 model replica per rank, FP16 compute, double quantisation
- deterministic Phase 2 data generation, leakage audit and target validation
- base-vs-SFT evaluation on `test` and `ood_test`
- rank-zero artefact ownership, per-rank diagnostics, checkpointing, resumption and
  adapter verification
- CPU-only regression tests for distributed environment handling, batch arithmetic,
  `TrainingArguments`, rank-zero writes, CLI construction and configuration

Out of scope:

- model or tensor sharding, DeepSpeed, FSDP, Ray, vLLM or pipeline parallelism
- BF16, FlashAttention-2 or CPU fallback
- TRL, GRPO/RLVR, PPO or any reinforcement-learning update in Phase 3
- new reward implementations or a second energy-task implementation
- merged full-model weight export (adapters are exported instead)
- claiming T4 or model-quality validation without an executed Kaggle run

## Hardware and runtime

Primary target: exactly two Tesla T4 GPUs, 16 GB each, on one Kaggle node.

`distributed_preflight()` refuses to proceed when:

- CUDA is unavailable
- the visible GPU count is not exactly two
- either GPU name does not contain `t4` (when `experiment.require_t4: true`)
- either GPU has less than 14 GiB total memory
- `torch.distributed` is unavailable or NCCL is unavailable
- `WORLD_SIZE`/`LOCAL_WORLD_SIZE` do not match the configured world size when launched
  through torchrun
- `LOCAL_RANK` does not identify a visible GPU

The original `preflight()` remains the single-GPU fallback gate. The fallback configuration
is `configs/gridrl/sft_experiment.yaml`; the dual-T4 configuration is
`configs/gridrl/sft_dual_t4.yaml`.

Target stack:

```text
torch        2.11.0+cu130
CUDA         13.0
transformers 5.20.2
peft         0.21.2
accelerate   1.15.0
bitsandbytes 0.50.2
```

Kaggle's CUDA PyTorch is reused. Do not downgrade `torch` or CUDA to satisfy a package
pin.

## Distributed training design

`torchrun --standalone --nnodes=1 --nproc-per-node=2` launches two processes. Each process:

1. Reads `LOCAL_RANK`, `RANK`, `WORLD_SIZE` and `LOCAL_WORLD_SIZE` from the environment.
2. Calls `torch.cuda.set_device(local_rank)`.
3. Initialises the NCCL process group with `env://` exactly once.
4. Loads a complete quantised replica with `device_map=f"cuda:{local_rank}"`.
5. Verifies that the model's first parameter is on the expected device.
6. Leaves DDP wrapping, gradient all-reduce and checkpoint coordination to
   `transformers.Trainer` and Accelerate.

There is no manual `DistributedDataParallel` wrapper, no manual gradient averaging, no
dataset sharding and no `device_map="auto"`. Accelerate's data loader shard gives each
rank different examples from the same logical stream.

`TrainingArguments` pins:

- `ddp_backend="nccl"`
- `ddp_find_unused_parameters=False`
- `fp16=True`, `bf16=False`
- `gradient_checkpointing=True`
- `gradient_checkpointing_kwargs={"use_reentrant": False}`

The process group is destroyed in a `finally` block. A worker failure propagates a nonzero
torchrun exit code; the launcher refuses to treat the run as successful.

## Effective batch size

The single-GPU run used micro-batch 1 and gradient accumulation 8. The dual-T4 run uses:

```text
per-device micro-batch 1
x gradient accumulation 4
x world size 2
= effective global batch 8
```

`global_step` counts optimiser updates, not micro-batches. `run_sft` recomputes the
effective batch and fails if it differs from `distributed.effective_batch_size`.

## Data

### Reuse of Phase 2

Phase 3 reuses:

- `src/gridrl/data/generate.py` for deterministic generation
- `DatasetRecord` (`task`, `reference`, `prompt`, `target`) from Phase 2
- `render_prompt` and `build_target` for the prompt and canonical target
- `check_leakage` for duplicate, cross-split and train/OOD leakage checks
- `parse_response`, `validate`, `check_allocation` and `independent_feasibility`
- `optimality_record` and `summarise_optimality`

No second task or reward implementation exists.

### Dataset sizes

- `configs/gridrl/sft.yaml`: 2000 train / 250 validation / 500 test / 500 OOD
- `configs/gridrl/sft_smoke.yaml`: 32 / 8 / 8 / 8
- `configs/gridrl/sft_dual_t4.yaml`: training configuration with `smoke` and `full` mode
  overrides

Only the selected mode changes dataset config, dataset directory, output directory,
epoch/step schedule and evaluation limits. Explicit `dataset_dir` and `output_dir`
arguments are honoured verbatim and are never rebased beneath a read-only source mount.

### Chat prompt and target

The model receives:

- a fixed system prompt (`data.system_prompt`)
- the Phase 2 user prompt
- the Phase 2 canonical JSON target as the assistant message

Training and evaluation both call `render_chat_prompt_ids`, so prompt construction is
identical. The Qwen chat template is used through `tokenizer.apply_chat_template`.

### Completion-only loss masking

For each record:

1. Tokenise the system + user messages with `add_generation_prompt=True` to obtain
   `prompt_ids`.
2. Tokenise the full system + user + assistant conversation with
   `add_generation_prompt=False` to obtain `full_ids`.
3. Require `full_ids[:len(prompt_ids)] == prompt_ids`. If this fails, the run fails loudly.
4. Set labels to `[-100] * len(prompt_ids) + completion_ids`.

Every system, user, chat-template and padding token has label `-100`; only assistant JSON
tokens contribute to the loss.

### Overlong policy

The pipeline never silently truncates a target. Budgets:

- `max_seq_length: 512`
- `max_prompt_tokens: 384`
- `max_completion_tokens: 128`
- `max_filtered_fraction: 0.05`

Examples are filtered and counted by reason (`prompt_over_budget`, `completion_over_budget`,
`sequence_over_budget`). The run fails when all examples are filtered or the filtered
fraction exceeds the configured limit. `data_stats.json` records kept/filtered counts,
reasons, token statistics and maxima.

## Model and quantisation

- base model: `Qwen/Qwen2.5-1.5B-Instruct`
- compute dtype: `float16`
- 4-bit loading: `load_in_4bit: true`
- quantisation type: `nf4`
- double quantisation: `true`
- compute dtype inside 4-bit layers: `float16`
- attention implementation: `sdpa`
- `use_cache: false` during training

Configuration rejects `bf16`, `flash_attention_2`, unquantised loading and non-FP16
compute.

## LoRA

- rank `r: 8`
- `lora_alpha: 16`
- `lora_dropout: 0.05`
- target modules: `q_proj`, `k_proj`, `v_proj`, `o_proj`
- task type: `CAUSAL_LM`
- bias: `none`

`inject_lora` verifies that every target module exists, freezes the base model through
`prepare_model_for_kbit_training`, injects the adapter, and records trainable/frozen counts
and target-module counts.

## Training pipeline

`run_sft` performs:

1. Load and validate the experiment configuration.
2. Resolve project, dataset and output paths, honouring explicit overrides.
3. Validate the distributed or single-GPU hardware target.
4. Initialise the process group and assign `cuda:{LOCAL_RANK}`.
5. On rank zero only: generate the dataset if absent, run the leakage audit, and write
   shared configuration, environment, hardware and dataset artefacts.
6. Load the tokenizer and one complete 4-bit replica on the rank's GPU.
7. Inject LoRA and verify placement, trainable parameters and frozen parameters.
8. Tokenise train/validation splits with completion-only labels.
9. Run a real forward/backward probe and require finite, nonzero gradients.
10. Snapshot trainable parameters and gather initial LoRA checksums from every rank.
11. Train with `transformers.Trainer`, recording losses, gradient-hook norms, optimiser
    steps, gradient-sync checks and parameter-sync checks.
12. Evaluate validation loss.
13. Compute the L2 parameter delta.
14. On rank zero only: save the adapter and tokenizer, verify adapter files, reload the
    saved adapter and compare greedy output with the in-memory adapter.
15. Gather per-rank diagnostics and write aggregated artefact files.
16. Destroy the process group.

Rank zero owns every shared artefact write. Per-rank reports are written to memory, then
gathered with `torch.distributed.all_gather_object` and published once. Barriers separate
dataset generation, artefact publication and teardown so no rank reads a partially written
file.

### Checkpoints and resumption

`Trainer` writes checkpoints under `<output>/checkpoints/`. Only the main process saves.
`training.resume_from_checkpoint` accepts `null`, `true`, `"auto"` or an explicit path;
`resolve_resume_checkpoint` resolves the same path on every rank. `--resume-from-checkpoint`
overrides the configuration.

### Distributed verification evidence

`distributed.json` and `run_complete.json` include:

- world size, global rank, local rank and local world size
- GPU name and device for each rank
- trainable parameter count for each rank
- initial and final LoRA parameter checksums for every rank
- whether final checksums match across ranks
- optimizer-step gradient checksums, gathered across ranks, with a `synchronised` flag
- parameter checksums at logging intervals
- optimizer step count and peak allocated/reserved VRAM per rank
- the first training batch fingerprint per rank and whether the ranks consumed
  different examples
- forward/backward probe results per rank
- adapter reload comparison

The smoke contract is at least one real optimizer update, identical final LoRA checksums
across ranks, finite/nonzero gradients on both ranks, and adapted predictions. A CPU test
cannot establish these GPU properties.

## Evaluation

Base and SFT evaluation use exactly the same:

- Phase 2 tasks
- system prompt and chat template
- greedy decoding (`do_sample: false`, `num_beams: 1`)
- `max_new_tokens: 192`
- Phase 2 independent validator
- Phase 2 optimality-gap implementation

Evaluation uses one complete replica on an explicitly selected GPU (`gpu_index`, default
0). It tolerates a two-GPU host but never shards a model. Running base and SFT evaluation
after training keeps the two methods identical and avoids introducing threaded CUDA
inference into the validated path.

Reported per split (`test` and `ood_test`):

- JSON parse rate
- schema-valid rate
- allocation/constraint-valid rate
- feasible-claim rate and infeasible-claim rate
- false-feasible and false-infeasible claim counts/rates
- combined false-claim rate
- infeasibility reason-match rate
- exact-match rate
- correctness class counts
- mean and median optimality gap, plus tolerance/eligibility counts
- latency distribution (mean, median, p95, min, max)
- output-token distribution and max-new-token hit rate

Gaps are computed only for valid feasible allocations. Infeasible tasks, malformed outputs
and false claims are counted separately.

`comparison.json` reports base and SFT values and their deltas for each split.

## Artefacts

Smoke output: `/kaggle/working/voltrl_artifacts/dual_smoke/`.
Full output: `/kaggle/working/voltrl_artifacts/dual_full/`.

Training:

```text
run_complete.json
config.json
environment.json
hardware.json
dataset_audit.json
data_stats.json
lora_report.json
probe.json
gradient_audit.json
parameter_delta.json
distributed.json
adapter_files.json
adapter_reload.json
vram.json
launch.json
launch.log
adapter/
checkpoints/
```

Evaluation:

```text
evaluation/base/evaluation_meta.json
evaluation/base/<split>.jsonl
evaluation/base/<split>_summary.json
evaluation/sft/evaluation_meta.json
evaluation/sft/<split>.jsonl
evaluation/sft/<split>_summary.json
evaluation/comparison.json
```

Artefact writes are atomic and refuse to overwrite unless explicitly allowed.

## Testing and honesty policy

CPU tests cover configuration validation, effective batch arithmetic, environment parsing,
rank/device assignment, fake-torch hardware validation, process-group initialisation,
`TrainingArguments`, rank-zero artefact ownership, path overrides, torchrun command
construction, chat masking, overlong filtering, split checking, metrics, comparison,
packaging determinism and notebook structure.

These tests use mocks and do not prove DDP correctness. GPU-only paths (model loading,
4-bit quantisation, NCCL all-reduce, Trainer execution, generation, VRAM measurement,
adapter reload) are exercised only on Kaggle. Until an actual two-T4 run executes and its
artefacts are reviewed, no claim of T4 validation, DDP success or model quality is made.

## Commands

CPU checks:

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q
.venv/bin/ruff check .
```

Prepare data (CPU):

```bash
PYTHONPATH=src python scripts/gridrl/prepare_sft_data.py \
  --dataset-config configs/gridrl/sft_smoke.yaml \
  --dataset-dir data/gridrl/sft_smoke
```

Package source:

```bash
PYTHONPATH=src python scripts/gridrl/package_source.py \
  --output dist/voltrl_phase3_source.zip
```

Dual-T4 smoke run:

```bash
torchrun --standalone --nnodes=1 --nproc-per-node=2 \
  scripts/gridrl/train_sft.py \
  --config configs/gridrl/sft_dual_t4.yaml --mode smoke \
  --project-root /kaggle/working/voltrl_src \
  --dataset-dir /kaggle/working/voltrl_data/dual_smoke \
  --output-dir /kaggle/working/voltrl_artifacts/dual_smoke \
  --overwrite
```

Single-GPU fallback:

```bash
python scripts/gridrl/train_sft.py \
  --config configs/gridrl/sft_experiment.yaml --mode smoke \
  --project-root /kaggle/working/voltrl_src --overwrite
```

Evaluation:

```bash
python scripts/gridrl/evaluate_sft.py \
  --config configs/gridrl/sft_dual_t4.yaml --mode smoke \
  --label base --gpu-index 0 \
  --dataset-dir /kaggle/working/voltrl_data/dual_smoke \
  --output-dir /kaggle/working/voltrl_artifacts/dual_smoke \
  --project-root /kaggle/working/voltrl_src --overwrite

python scripts/gridrl/evaluate_sft.py \
  --config configs/gridrl/sft_dual_t4.yaml --mode smoke \
  --label sft --gpu-index 0 \
  --adapter-dir /kaggle/working/voltrl_artifacts/dual_smoke/adapter \
  --dataset-dir /kaggle/working/voltrl_data/dual_smoke \
  --output-dir /kaggle/working/voltrl_artifacts/dual_smoke \
  --project-root /kaggle/working/voltrl_src --overwrite

python scripts/gridrl/compare_sft.py \
  --base-dir /kaggle/working/voltrl_artifacts/dual_smoke/evaluation/base \
  --sft-dir /kaggle/working/voltrl_artifacts/dual_smoke/evaluation/sft \
  --output /kaggle/working/voltrl_artifacts/dual_smoke/evaluation/comparison.json \
  --overwrite
```
