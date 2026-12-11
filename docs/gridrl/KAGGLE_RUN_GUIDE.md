# PostRL v3 — Kaggle Dual-T4 Run Guide

> **Mandatory pre-change reading:** Read [ENGINEERING_LESSONS_AND_GUARDRAILS.md](ENGINEERING_LESSONS_AND_GUARDRAILS.md) before modifying the notebook, training pipeline, evaluation code, configs or run workflow. It records concrete execution mistakes and required checks.
Use `notebooks/kaggle/postrl-v3.ipynb` for the current Phase 3.1 two-GPU QLoRA SFT experiment. The notebook preserves the working execution sequence from `postrl-v2.ipynb`, but removes runtime source/config patching and duplicate smoke launches.

## 1. Build and upload the v3 source archive

From the repository root:

```bash
PYTHONPATH=src python scripts/gridrl/package_source.py \
  --output dist/postrl_phase3_source_v3.zip
```

Upload `dist/postrl_phase3_source_v3.zip` as a Kaggle dataset and attach it to the notebook. The archive is deterministic and includes the source, configs, scripts, tests, docs and Kaggle notebooks. It excludes generated datasets, results, model weights, adapters and checkpoints.

## 2. Configure Kaggle

Create or open a Kaggle notebook using `notebooks/kaggle/postrl-v3.ipynb`. Select **GPU T4 x2** and enable Internet if the base model is not already cached.

Before the version check, the notebook installs `bitsandbytes==0.50.2` only when needed, using `pip --no-deps` so Kaggle's PyTorch/CUDA stack is not modified. Internet access is needed if that package must be downloaded.

The notebook runs with three dedicated v3 configurations: `configs/gridrl/sft_dual_t4_v3.yaml`,
`configs/gridrl/sft_smoke_v3.yaml` and `configs/gridrl/sft_v3.yaml`. Their saved
experiment metadata points to the same absolute `dual_smoke_v3` and `dual_full_v3`
dataset and artifact paths used by the notebook. Generator identities are
`phase3-sft-smoke-v3` and `phase3-sft-v3`; these produce new manifests and prevent
a v2 dataset from being silently reused.

The notebook preflight expects:

```text
torch 2.11.0+cu130 / CUDA 13.0
transformers 5.20.2
peft 0.21.2
accelerate 1.15.0
bitsandbytes 0.50.2
```

Do not reinstall or downgrade PyTorch blindly. The notebook checks the installed environment and rejects incompatible GPU counts, GPU types or compute capability.

## 3. Default run: smoke acceptance

Keep these setup values for the first run:

```python
RUN_BASE_EVAL = True
RUN_FULL = False
OVERWRITE = False
OVERWRITE_EVALUATIONS = False
RESET_OUTPUTS = False
RESET_DATASETS = False
FULL_RESUME_FROM_CHECKPOINT = None
```

The notebook uses isolated paths:

- Dataset: `/kaggle/working/postrl_data/dual_smoke_v3`
- Smoke outputs: `/kaggle/working/postrl_artifacts/dual_smoke_v3`
- Full dataset: `/kaggle/working/postrl_data/dual_full_v3`
- Full outputs: `/kaggle/working/postrl_artifacts/dual_full_v3`

These paths prevent pre-v3 datasets, adapters and evaluation results from being reused. The notebook accepts exactly one attached source archive named `postrl_phase3_source_v3.zip`, or one extracted source dataset containing `SOURCE_MANIFEST.json`. The manifest's schema, file count, member names, byte lengths and SHA-256 digests are checked before extraction. The notebook computes a source fingerprint from the extracted Python source, scripts, YAML configs, notebook and training requirements, plus a runtime fingerprint for Python, CUDA, cuDNN and installed packages. Completed training/evaluation reuse is rejected when either fingerprint differs from the current archive/runtime. Completed evaluation reuse also requires schema-v2 metadata, verifies the adapter directory digest and both the JSONL-row and summary-file digests, then checks exact ordered task IDs, row counts and split labels. Modified, partial, reordered or stale evaluation artifacts are rejected. Paired base-vs-SFT comparison repeats the metadata, digest, model-revision, source/runtime and dataset-manifest checks rather than trusting summary files alone.

Smoke mode performs two optimiser updates with effective global batch size 8 (micro-batch 1 × 4 accumulation × 2 ranks). Before model training, the notebook checks dataset sizes, leakage/target audit, the Phase 3.1 672/128/800 token budget, chat-template tokenization, and the presence of both feasibility classes.

The DDP acceptance check verifies the class-balanced loss objective and inverse-frequency
class weights, finite nonzero forward/backward and training gradients, a nonzero LoRA
parameter delta, two T4 ranks on their assigned devices, distinct first batches,
gradient/parameter synchronization, optimiser updates, and deterministic adapter reload. The notebook then evaluates base and SFT on the same smoke tasks and creates a paired comparison.

**Smoke success proves pipeline execution, not model-quality improvement.**

## 4. Enable the full experiment

Only after the smoke acceptance cell passes, change `RUN_FULL = True` in the setup cell and rerun from the beginning. The completed smoke run is revalidated and reused.

The full-data preflight checks:

- 2,000 train / 250 validation / 500 test / 500 OOD examples
- class-balanced tokenized training data with both feasible and infeasible examples
- approximately 30% infeasible training examples after token filtering
- the Phase 3.1 672 prompt / 128 completion / 800 total token budget
- clean dataset leakage and target audits

Full SFT uses two epochs, 4-bit NF4 double quantisation, FP16 compute, LoRA rank 8 / alpha 16 / dropout 0.05, gradient checkpointing, micro-batch 1, gradient accumulation 4 and two-rank NCCL DDP.

The base-model evaluation is performed on the full 500-example test and 500-example OOD sets; SFT is evaluated on the same tasks. Evaluation uses greedy decoding and the independent environment validator. Test and OOD metrics are kept separate.

## 5. Safe reruns and resume

- `OVERWRITE = True`: start a fresh training run. The trainer removes the prior checkpoint and adapter directories plus stale training metadata before writing new provenance; it preserves the parent launch logs and generated dataset. Evaluation reuse is also invalidated so metrics cannot accidentally describe an older adapter.
- `OVERWRITE_EVALUATIONS = True`: rebuild evaluations without retraining.
- `RESET_OUTPUTS = True`: clear the selected artifact directories. When full mode is enabled, both smoke and full artifacts are cleared.
- `RESET_DATASETS = True`: regenerate the selected dataset directories. When full mode is enabled, both smoke and full datasets are cleared.
- For an interrupted full run, set `FULL_RESUME_FROM_CHECKPOINT = "auto"`. Do not set this for a completed run, and do not combine resume with output/data resets or overwrite. The notebook rejects a resume request when `run_complete.json` already exists. Rerun the notebook from the beginning.
- Automatic checkpoint selection ignores incomplete or inconsistent checkpoints. A resumable checkpoint must contain a valid `trainer_state.json`, adapter config and weights, optimizer state, scheduler state, RNG state for every DDP rank, and `scaler.pt` when FP16 is enabled. Its recorded `global_step` must match the `checkpoint-N` directory suffix, and that step must be below the saved `max_steps`. The selected checkpoint must be a direct child of the same run's `checkpoints/` directory. `save_only_model=False` is explicitly required; a model-only checkpoint is not resumable. If `"auto"` finds no checkpoint with all these files, training stops with an explicit error instead of silently starting from fresh optimizer state.
- Before resuming, the trainer verifies the saved configuration, exact dataset manifest, a SHA-256 fingerprint of the source code/scripts/configs/notebook/requirements, and the Python/CUDA/package-version fingerprint. Missing or mismatched provenance stops the resume before old metadata is rewritten. A run created before these fingerprints existed cannot be resumed; start a fresh output directory instead. Do not resume after changing source, training hyperparameters, dataset or runtime versions.
- The training acceptance gate now checks the actual Trainer optimizer-step count against its computed target, not merely that one or more updates occurred. A run is not marked complete when training stopped early.

A pre-v3 `run_complete.json` or evaluation is never considered a valid v3 run because it lives outside the v3 directories and does not share the v3 configuration/data manifest.

## 6. Inspect and export the run

The full run writes:

- `run_complete.json`, `distributed.json`, `config.json`
- `hardware.json`, `environment.json`, `data_stats.json`, `dataset_audit.json`
- `lora_report.json`, `probe.json`, `gradient_audit.json`, `parameter_delta.json`
- `adapter_files.json`, `adapter_reload.json`, `vram.json`
- `launch.json`, `launch.log`, `adapter/`
- `evaluation/base/`, `evaluation/sft/`, `evaluation/comparison.json`
- `postrl_full_evaluation_report_v3.json`
- `postrl_dual_t4_full_v3_artifacts.zip`

The report includes training/validation losses, class counts and weights, distributed diagnostics, test/OOD metrics, per-family metrics, task-ID hashes and prioritised failure examples. It distinguishes false-feasible claims, false-infeasible claims, valid allocations, infeasibility-reason accuracy and optimality. It also reports exact-format JSON cleanliness separately from parseability, schema validity and task validity: a correct JSON object wrapped in explanatory prose may be parseable and schema-valid, but does not count as a clean strict-format response.

Do not commit model adapters, checkpoints, generated datasets or run artifacts to Git.

## 7. Failure interpretation and claim limits

A JSON/schema-valid response can still be physically infeasible. Prior baseline evaluation showed that the model could report infeasible tasks as feasible; Phase 3.1 changes training data, prompt and loss to target that failure mode, but these changes do not guarantee it is solved. Check the full test and OOD reports before drawing conclusions.

Do not present a higher feasibility accuracy as sufficient if the false-feasible rate, valid allocation rate, infeasibility-reason accuracy or OOD performance regresses. Do not collapse test and OOD metrics into one headline. Do not claim Phase 3.1 quality improvements until the full v3 experiment has completed on the actual Kaggle hardware.

CI validates Python tests, notebook structure/syntax and lint. It does not substitute for a real Kaggle two-T4 DDP run.
