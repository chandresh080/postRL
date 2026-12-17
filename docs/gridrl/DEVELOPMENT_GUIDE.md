# Development Guide

This guide defines the maintenance workflow for PostRL's data, environment, training,
and evaluation code. It describes current engineering expectations rather than a
chronology of development incidents.

## Change workflow

Before making a change, inspect the current branch and the complete execution path.
Identify affected callers, configuration files, tests, scripts, notebooks, and generated
artefacts. Search for duplicated constants and stale references before editing.

Keep each change focused. Prefer explicit interfaces and small, testable functions.
Avoid introducing abstraction layers for one-off operations. Keep implementation in
`src/gridrl/`; scripts should provide command-line entry points, while notebooks should
orchestrate the reusable modules.

## Notebook execution

Treat data preparation, preflight, training, evaluation, and reporting as separate
operations. A flag controls only the cell or function that reads it; it does not execute
other stages automatically.

Before running a cell, identify its purpose and side effects. Check whether it creates
data, downloads a model, allocates a GPU, starts training, evaluates a model, overwrites
artefacts, or exports files. Use a stable code anchor when referring to a notebook step,
and verify its current cell position after edits.

A report or export step should validate the artefacts produced by earlier stages. It
must not be presented as a training launcher. Missing completion markers should trigger
inspection of the run directory, logs, checkpoints, and configuration rather than an
assumption that training failed.

## Training and distributed execution

Validate the selected configuration, dataset manifest, token budgets, class distribution,
and output paths before loading a model. Do not reuse datasets, adapters, or checkpoints
when their recorded source, configuration, or runtime provenance differs.

For distributed runs, verify process count, rank-to-device assignment, distinct data
shards, gradient synchronization, optimizer updates, and adapter reload. A two-GPU
training run does not imply that evaluation is distributed; document the evaluator's
actual device and batching behaviour.

The current evaluation implementation processes examples individually on the selected
GPU. Treat performance estimates as unverified until measured on the target runtime.
Long-running loops should report progress and stage timings.

## Artefact lifecycle

Inspect existing output directories before enabling overwrite, reset, or resume options.
A resumable checkpoint must contain the full optimizer, scheduler, model-adapter, and
per-rank state required by the configured training process. Verify that checkpoint
metadata matches the current configuration, dataset, source tree, and runtime.

Keep generated datasets, model weights, adapters, checkpoints, credentials, logs, and
experiment outputs out of version control unless a small, explicitly curated fixture is
required by a test.

## Validation and reporting

Run lint and the CPU test suite before merging:

```bash
make check
```

Notebook JSON and structural checks are part of the automated test suite. CPU tests do
not establish GPU compatibility, NCCL correctness, throughput, or model quality. Validate
those properties on the target Kaggle hardware and report only measurements that were
actually observed.

Keep test and out-of-distribution metrics separate. Report parseability, schema validity,
physical constraint satisfaction, feasibility decisions, and allocation optimality as
distinct measures. A valid JSON response or correct feasibility label does not by itself
establish a valid dispatch solution.

## Review checklist

- Does the change solve a specific problem without altering unrelated behaviour?
- Are configuration defaults and supported execution modes explicit?
- Are error messages actionable and independent of internal milestone names?
- Are comments limited to non-obvious rationale, invariants, and constraints?
- Are tests updated for changed behaviour and output contracts?
- Have the exact diff and generated-file changes been reviewed?
- Are performance and model-quality claims supported by target-runtime evidence?
