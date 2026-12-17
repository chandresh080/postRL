# Engineering Lessons and Change Guardrails

**Status:** Living incident log and mandatory checklist for future PostRL changes.
**Recorded:** 2026-12-11
**Scope:** PostRL Phase 3.1 dual-T4 QLoRA SFT, Kaggle notebook execution, evaluation and artifact reporting.

This document records concrete mistakes made during the recent assistant-led review and run guidance, along with checks that must prevent their recurrence. It is not a claim that every historical issue in the repository has been audited. Confirmed facts are separated from proposed follow-up work.

## 1. Mandatory rule: read before changing anything

Before editing source, tests, configuration, the Kaggle notebook or run documentation, read this file together with NOTEBOOK_CODE_QUALITY.md. For Kaggle or Phase 3.1 work, also read KAGGLE_RUN_GUIDE.md and PHASE3_SFT_DESIGN.md. Inspect the current branch and current file contents before acting; do not rely on conversation memory alone.

The root AGENTS.md makes this a repository-level instruction for coding agents.

## 2. Incident log: mistakes and their prevention

### 2.1 Notebook cell confusion: report cell mistaken for training execution

**What happened:** Execution guidance was initially given without first mapping the actual notebook cells. The user repeatedly ran the final report/diagnostic cell, which checks for run_complete.json and raises when the full run has not produced it. The traceback was therefore interpreted as a training problem before the exact notebook cell map was inspected.

**What the evidence showed:** A read-only diagnostic found that the full output directory did not exist, no full-run completion/failure/config markers or checkpoints existed, and the only completion marker was for the smoke run. This indicated that the full training cell had not yet produced a run; it did not establish a failed training attempt.

**Prevention:** Before telling someone to execute a notebook cell, inspect the exact current notebook and identify the target by both cell index and a distinctive code anchor. State the cell's purpose and side effects. In the current postrl-v3.ipynb snapshot on the recorded branch, cell 26 is the full-data preflight, cell 28 is full base evaluation + training + SFT evaluation + comparison, and cell 30 is final diagnostics/report generation. These indices are not permanent: re-check them after notebook edits.

Never tell the user to rerun a report cell to start training. The report cell is downstream and requires the training completion marker and, when enabled, the comparison artifact.

### 2.2 One RUN_FULL flag controls multiple independent notebook stages

**What happened:** RUN_FULL is used as a gate in the full-data preflight, full-training pipeline and final report cell. Guidance to toggle the flag without explicitly naming the cell made the instructions ambiguous. Rerunning the setup cell also resets runtime flags to their defaults.

**Prevention:** Do not treat RUN_FULL=True as a command that launches every stage. It only enables the code in whichever cell is actually executed. The operator must run the preflight cell, then the training cell, then the report cell after completion. Do not rerun setup merely to change a flag unless the consequences are understood.

**Required future improvement:** Replace the shared flag with explicit stage flags such as RUN_FULL_PREFLIGHT, RUN_FULL_TRAINING and BUILD_FULL_REPORT, or introduce a validated stage runner with explicit prerequisites. Add clear cell-level status messages and assertions so a wrong-order execution reports the required prior stage instead of a generic missing-file error.

### 2.3 Stale token-budget assertion

**What happened:** An earlier preflight snippet contained an obsolete expected budget of 520 prompt / 128 completion / 680 total tokens, while Phase 3.1 configuration and the updated notebook use 672 / 128 / 800. This stale assertion would reject the intended v3 full configuration.

**Prevention:** When changing a shared configuration value, search all source files, YAML configs, notebooks, tests and docs for the old and new values. Do not update only the YAML or only one notebook cell. Validate that smoke and full configurations, preflight assertions and documentation agree.

**Current verified budget:** 672 prompt tokens, 128 completion tokens and 800 total sequence tokens.

### 2.4 Evaluation was not reviewed as part of the dual-GPU performance design

**What happened:** The two-T4 DDP training path was reviewed and smoke-tested, but the evaluation implementation's device and batching constraints were not surfaced before the full experiment was recommended. This was a missed design-review issue.

**Confirmed implementation behaviour:** The current evaluation code iterates through records one at a time. It rejects evaluation batch sizes other than 1. The run_evaluation function defaults to gpu_index=0 and loads the model on that device. Consequently, base evaluation and SFT evaluation each process the 500 test and 500 OOD examples serially on one GPU, while the second T4 is not used for evaluation. With both model labels enabled, this is up to 2,000 individual generation calls across the two evaluation phases.

**Prevention:** Before any full run, inspect evaluation's record loop, generation API, batch-size constraints, GPU selection and model load/release lifecycle. Document whether inference is single-GPU, batched, or sharded. Do not imply that DDP training automatically means distributed evaluation.

**Required future improvement:** Implement and benchmark batched greedy inference and two-GPU evaluation sharding as a separate change. Preserve task IDs, deterministic decoding, validator semantics, metrics, split labels and original output order. Test equivalence against the current single-GPU evaluator before adopting it.

### 2.5 Runtime estimates were presented with more confidence than the evidence supported

**What happened:** Runtime estimates for base and SFT evaluation were inferred from prior-run numbers and approximate per-example costs, rather than benchmarked on the current Phase 3.1 evaluation path. This could mislead the user about expected wait time or whether a job is stuck.

**Prevention:** Clearly label estimates as unverified. Prefer observed per-stage wall time, examples per second and current GPU utilisation. Do not give a precise completion estimate without an applicable measurement. Add progress indicators or periodic reporting to long evaluation loops so a quiet notebook cell is not mistaken for a hung process.

### 2.6 Guidance was given before inspecting the whole execution path

**What happened:** Initial advice focused on isolated snippets and flags. The exact notebook cell map, stage ordering and source-level evaluator implementation were inspected only after repeated errors and user follow-up.

**Prevention:** For notebook execution or debugging requests, inspect the whole relevant execution path first: setup, imports, configuration, dataset preflight, base evaluation, training, SFT evaluation, comparison and final reporting. Identify which stages have already run and which artifacts exist before recommending reruns.


### 2.7 Custom SFT loss was not scaled for gradient accumulation

**What happened:** The custom `LossRecordingTrainer.compute_loss` returns a class-weighted mean over the current micro-batch. It does not normalise that loss over the complete gradient-accumulation window. Under the pinned Transformers 5.20.2 implementation, `Trainer.training_step` infers `model_accepts_loss_kwargs=True` when the unwrapped model's forward signature accepts `**kwargs`. Qwen2 does. With the default `loss_is_scaled_for_ga=None` and a non-null `num_items_in_batch`, Trainer therefore treats the custom loss as already scaled and skips division by `gradient_accumulation_steps`.

**Impact:** For the dual-T4 configuration with four accumulation micro-batches, the loss passed to backward was not divided by four as intended. This can materially change gradient magnitudes and clipping frequency. The resulting parameter-update or model-quality effect has not been measured; do not infer an exact four-fold effective learning-rate change because AdamW and gradient clipping intervene.

**Correction:** Mark the custom Trainer subclass with `loss_is_scaled_for_ga = False`, and accept `num_items_in_batch` explicitly while intentionally leaving it out of the per-example class-balanced objective. Trainer then applies its documented accumulation scaling before backward.

**Prevention:** A dependency-free CPU regression test mirrors the relevant Transformers 5.20.2 `training_step` scaling branch. It exercises the custom `compute_loss` path and checks the returned loss and a backward-gradient sentinel against a four-microbatch average. Re-run this test whenever the pinned Transformers version or custom loss reduction changes. GPU/DDP execution remains a separate runtime validation.


## 3. Verified Phase 3.1 preflight snapshot

The full-data preflight completed successfully on 2026-12-11. The following values are observed results, not targets:

| Check | Observed result |
|---|---:|
| Train split | 2,000 |
| Validation split | 250 |
| Test split | 500 |
| OOD test split | 500 |
| Training examples retained | 2,000 / 2,000 |
| Validation examples retained | 250 / 250 |
| Filtered examples | 0 |
| Maximum prompt length | 629 / 672 |
| Maximum completion length | 85 / 128 |
| Maximum combined sequence length | 708 / 800 |
| Feasible training examples | 1,400 |
| Infeasible training examples | 600 (30.0%) |
| Feasible loss weight | 0.7142857 |
| Infeasible loss weight | 1.6666667 |
| Dataset audit | Passed |

Validation contained 206 feasible and 44 infeasible examples (17.6% infeasible). Keep this distribution difference visible when interpreting validation results; do not silently rebalance validation or test data.

A successful data preflight proves that data generation, audit and tokenization passed. It does not prove that full training started, completed, or improved model quality.

## 4. Current notebook stage contract

For the recorded postrl-v3.ipynb snapshot:

| Stage | Cell in recorded snapshot | What it does | What it does not do |
|---|---:|---|---|
| Full-data preflight | 26 | Ensures full dataset, audits split counts, loads tokenizer and tokenizes train/validation | Does not train or evaluate the model |
| Full pipeline | 28 | Optionally evaluates base model, launches two-rank SFT, evaluates SFT, compares results | Does not build the final diagnostic archive/report cell |
| Final diagnostics | 30 | Requires run_complete.json and comparison when enabled; validates outputs and writes report/archive | Does not start training or create run_complete.json |

The setup cell initializes RUN_FULL=False. If setup is rerun, the operator must reapply the intended flags. A true flag does not execute other cells automatically.

The full trainer writes run_complete.json only after its training acceptance checks pass and its completion artifacts are written. A missing file is a prerequisite/state signal, not by itself evidence of a CUDA or training failure. Inspect the exact configured FULL_OUTPUT_DIR, run_failed.json, config.json, checkpoints and launch logs before deciding whether to resume, restart or rerun.

Do not set OVERWRITE, RESET_OUTPUTS, RESET_DATASETS or FULL_RESUME_FROM_CHECKPOINT speculatively. Inspect existing artifacts and provenance first.

## 5. Mandatory pre-change checklist

### Repository and source inspection

- Confirm repository, branch, PR state and current branch head SHA before writing.
- Read AGENTS.md, this document, NOTEBOOK_CODE_QUALITY.md and relevant design/run guides.
- Fetch the current notebook and source/config files from the target branch; do not assume a local or uploaded notebook is the latest.
- Identify all callers, config overrides, notebook cells, scripts and tests affected by the change.
- Search for stale constants, old path strings, duplicate assertions and obsolete run flags.
- Keep training/evaluation code in source modules; notebooks should orchestrate those modules.

### Execution and side-effect analysis

- State the exact command or notebook cell to run, preferably with a stable code anchor as well as its current cell index.
- Describe whether it generates data, downloads/loads a model, allocates GPUs, evaluates, trains, overwrites artifacts or exports files.
- Distinguish preflight success from training completion and model-quality success.
- Before long jobs, verify GPU count/type, model/config/data paths, split sizes, token budgets, class distribution, audit status and output-directory state.
- Check what RUN_BASE_EVAL enables and where it runs. The current implementation evaluates on GPU 0 with batch size 1.
- Add progress reporting and stage timing to long-running loops; don't use quiet output as the only progress signal.

### Validation before commit

- Run relevant unit and integration tests, lint and notebook JSON/structure validation.
- For tokenization changes, verify smoke and full budgets plus no unintended truncation/filtering.
- For DDP changes, verify both ranks, assigned devices, distinct data shards, synchronized updates, parameter equality and adapter reload.
- For evaluation changes, compare exact task IDs, output ordering, metric parity and validator results against a known reference run.
- Do not claim GPU or runtime performance results without measurements from the target hardware.
- Review the exact diff and ensure datasets, model weights, adapters, checkpoints and generated run outputs are not committed.

## 6. Current known evaluation limitation and follow-up acceptance criteria

The present evaluator is intentionally conservative but slow: batch size 1, one record at a time, GPU 0 by default. This limitation should be fixed in a separate, testable change after the current full run is safe to finish. Do not alter an active training/evaluation run's source or artifacts mid-run.

A future distributed/batched evaluator should not be accepted solely because it is faster. It must demonstrate:

- Exact coverage of every expected task exactly once across ranks.
- No duplicates, omissions or cross-split contamination.
- Correct restoration of deterministic dataset order before writing JSONL.
- Identical decoding settings and validator/optimality calculations.
- Metric parity with the current single-example evaluator on a fixed test set.
- Correct padding and attention masks for unequal prompt lengths.
- Safe rank-zero artifact writing and complete provenance.
- Measured throughput, latency and peak VRAM on the two-T4 Kaggle environment.

## 7. How to extend this incident log

When another mistake is found, add a dated subsection with: (1) what was expected, (2) observed evidence, (3) actual root cause, (4) user or experiment impact, (5) preventive code/test/documentation change, and (6) verification result. Do not record a hypothesis as a confirmed root cause, and do not mark a proposed fix as implemented until it is merged and tested.

The goal is not to accumulate apologies; it is to convert mistakes into explicit engineering controls.
