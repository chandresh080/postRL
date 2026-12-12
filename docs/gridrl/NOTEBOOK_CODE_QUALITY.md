# Additional Engineering Requirements — Code Quality, Maintainability & Notebook Presentation

> **Mandatory pre-change reading:** Read [ENGINEERING_LESSONS_AND_GUARDRAILS.md](ENGINEERING_LESSONS_AND_GUARDRAILS.md) before modifying the notebook, training pipeline, evaluation code, configs or run workflow. It records concrete execution mistakes and required checks.
These requirements apply to the entire PostRL repository, with particular attention to the new dual-T4 DDP implementation and Kaggle notebook.

The objective is to produce professional research-engineering code that looks deliberately written and maintained by an experienced Applied Scientist or ML Engineer.

Do not optimise for code volume, excessive documentation or visual decoration. Optimise for clarity, correctness, maintainability and ease of technical review.

## 1. General coding philosophy

Write clean, production-quality research code.

Every module, class and function should have a clear responsibility.

Follow these principles:

- Prefer straightforward implementations over unnecessary abstractions.
- Keep functions focused and reasonably short.
- Avoid deeply nested control flow.
- Use descriptive, technically meaningful variable names.
- Add type hints to public functions and important interfaces.
- Use explicit exceptions for expected failure conditions.
- Avoid unnecessary global state.
- Avoid duplicated logic.
- Avoid unnecessary intermediate variables.
- Keep configuration separate from implementation.
- Do not introduce abstractions that have only one trivial use.
- Do not sacrifice readability to reduce line count.

A reader should be able to understand the training and evaluation pipeline by following the code naturally.

## 2. Commenting style — mandatory

Comments must be concise, technically meaningful and professionally written.

Write comments in the style of an experienced ML researcher explaining implementation decisions to another engineer.

### Preferred section formatting

Use restrained section separators:

```python
# --- Distributed setup ---
# Assign one training process to each visible T4.
```

Or:

```python
# --- Model loading ---
# Keep the quantised model fully resident on the assigned device.
```

For smaller sections, a single descriptive comment is sufficient:

```python
# Restore predictions to their original dataset order.
```

### Do not use

Avoid oversized decorative separators:

```python
# ============================================================
# STEP 1: INITIALIZE THE ENTIRE DISTRIBUTED TRAINING PIPELINE
# ============================================================
```

Avoid repetitive banner comments:

```python
# ---------------------------------------------------------
# 1. Verify CUDA availability
# ---------------------------------------------------------
```

Avoid comments that merely translate the following code into English:

```python
# Create a dictionary
results = {}
```

Avoid conversational or LLM-sounding comments:

```python
# Now let's load our model.
# Great! We have successfully initialized the GPU.
# This is where the magic happens.
# We are going to carefully verify everything.
# IMPORTANT: Make sure that everything works correctly.
```

Avoid excessive explanations inside source code.

### Commenting principles

Comments should primarily explain:

1. Why a non-obvious implementation decision exists.
2. What invariant must be preserved.
3. Why a particular configuration is necessary.
4. What a numerical or distributed operation guarantees.
5. Any important limitation that could otherwise cause incorrect usage.

Do not comment obvious assignments, imports or simple control flow.

Use docstrings for public functions and classes. Keep them concise and describe purpose, inputs or outputs where the signature is not self-explanatory.

Do not write paragraphs inside function bodies.

## 3. Python formatting and structure

Follow conventional Python style.

Use:

- PEP 8 formatting.
- Ruff for linting.
- Type annotations.
- Dataclasses or existing project configuration structures where appropriate.
- pathlib for filesystem operations.
- Logging for reusable application modules.
- Explicit configuration objects.
- Context managers for resource management.

Avoid:

- One-letter variables outside mathematical expressions or conventional loop indices.
- Unexplained magic numbers.
- Long functions performing multiple unrelated operations.
- Broad `except Exception` blocks that silently suppress errors.
- Unnecessary `print()` statements in library modules.
- Repeated configuration parsing.
- Runtime monkey-patching.
- Hidden import side effects.
- Reimplementing existing utilities.
- Private framework APIs when a supported public API exists.

Handle process cleanup, CUDA memory and distributed teardown explicitly.

Never silently continue after a failed distributed worker.

## 4. Notebook design — particularly important

The Kaggle notebook must look like a professional experimental notebook, not a Python script copied into Jupyter.

Keep it concise and research-oriented.

The notebook should primarily orchestrate the reusable implementations under `src/gridrl/`.

Do not place large training implementations, distributed worker functions, evaluation engines or configuration parsers directly inside notebook cells.

Those belong in Python modules.

### Notebook structure

Use a natural progression:

1. Environment and hardware verification.
2. Source and configuration setup.
3. Dataset preparation and validation.
4. Model and quantisation setup.
5. Base-model evaluation.
6. Distributed SFT smoke test.
7. Full SFT training.
8. SFT evaluation.
9. Comparative analysis.
10. Artefact export.

Each section should have a short Markdown heading and, where useful, one sentence describing its purpose.

### Cell design

Each cell should perform one coherent operation.

Prefer:

```python
from gridrl.training.distributed import preflight

hardware = preflight(require_world_size=2)
print(hardware.summary())
```

Instead of putting an entire hardware-validation implementation inside the notebook.

Prefer:

```python
dataset_report = prepare_sft_data(
    config=config,
    dataset_dir=dataset_dir,
)
```

Instead of reproducing dataset-generation logic in the notebook.

Prefer:

```python
training_result = launch_distributed_sft(
    config=config,
    dataset_dir=dataset_dir,
    output_dir=output_dir,
)
```

Instead of implementing training workers and checkpoint handling inline.

### Output presentation

Print only information that helps interpret the experiment.

For example:

```text
Hardware: 2 × Tesla T4
Precision: FP16
Quantisation: NF4
World size: 2
Effective batch size: 8
```

Avoid dumping entire configuration dictionaries, model objects, massive JSON structures or repetitive status messages unless explicitly needed for debugging.

Use compact tables for metrics and hardware measurements.

Keep diagnostic verbosity configurable.

## 5. Distributed training code quality

The DDP implementation requires particular care.

Separate responsibilities into appropriately named functions.

For example:

```python
initialize_distributed()
resolve_local_device()
validate_distributed_environment()
load_distributed_model()
build_training_arguments()
run_distributed_training()
save_rank_zero_artifacts()
finalize_distributed()
```

These are conceptual responsibilities, not a requirement to create one file per function.

Use existing Transformers Trainer and Accelerate distributed handling rather than manually implementing gradient synchronisation.

Avoid having multiple layers initialise or destroy the same process group.

Make rank-zero ownership explicit.

Do not mix:
- Hardware validation.
- Model initialisation.
- Dataset preparation.
- Training execution.
- Checkpoint writing.
- Final result aggregation.

Each should have a clear boundary.

## 6. Error handling and diagnostics

Errors should be informative without generating unnecessary output.

Bad:

```python
try:
    ...
except Exception as error:
    print("Something went wrong!")
```

Preferred:

```python
try:
    ...
except RuntimeError as exc:
    raise TrainingError(
        f"Distributed model initialisation failed on rank {local_rank}."
    ) from exc
```

For distributed failures:

- Report the failing rank.
- Preserve the original exception.
- Terminate other workers cleanly where possible.
- Avoid leaving partial checkpoints that appear successful.
- Ensure the main process receives the failure status.

Never silently fall back from CUDA to CPU, DDP to single-GPU training, or FP16 to another precision.

## 7. Documentation style

Documentation should be technically useful and concise.

Avoid repeatedly explaining the same architecture across the README, design document and notebook.

Use:

- README for project orientation and entry points.
- Design documents for methodology and implementation decisions.
- Run guides for practical instructions.
- Docstrings for code interfaces.
- Notebook Markdown for experiment context.

Do not use promotional language such as:

- Cutting-edge.
- Revolutionary.
- State-of-the-art.
- Extremely powerful.
- Seamlessly integrated.

Only describe capabilities that the implementation demonstrates.

## 8. Naming and consistency

Use consistent terminology across the repository.

Prefer:

- `local_rank`, `global_rank`, `world_size`.
- `dataset_dir`, `output_dir`, `checkpoint_dir`.
- `train_dataset`, `validation_dataset`.
- `base_model`, `sft_model`.
- `constraint_satisfaction_rate`.
- `optimality_gap`.

Avoid introducing different names for the same concept in different modules.

Keep configuration field names consistent with the existing Phase 2 and Phase 3 implementation.

## 9. No unnecessary code generation

Do not rewrite working modules merely to impose a different style.

Refactor only where it improves readability, correctness or maintainability.

Do not:
- Add unnecessary wrapper functions.
- Create multiple configuration layers for the same values.
- Add decorative ASCII architecture diagrams inside source files.
- Generate redundant README sections.
- Add unused dependencies.
- Leave dead code or abandoned implementations.
- Keep experimental alternatives that are no longer used.

Every new abstraction should have a defensible purpose.

## 10. Notebook-specific acceptance criteria

Before delivering the updated notebook:

1. Inspect every cell for unnecessarily long code.
2. Move reusable implementation into Python modules.
3. Remove oversized comment banners.
4. Remove conversational and repetitive comments.
5. Remove redundant imports.
6. Remove unnecessary print statements.
7. Ensure cells follow a clear execution order.
8. Ensure outputs are concise and informative.
9. Ensure restarting the kernel and running from the beginning is supported.
10. Ensure the notebook uses the actual distributed training implementation rather than pretending that two GPUs are being used.

Keep notebook cell titles descriptive and consistent.

The notebook should remain easy to navigate, understand and maintain.

## 11. Final quality audit

Before declaring the DDP implementation complete:

- Run Ruff.
- Run the complete CPU test suite.
- Check type consistency and public interfaces.
- Inspect all changed files.
- Remove unused imports and variables.
- Check for duplicated implementations.
- Verify that comments explain decisions rather than obvious operations.
- Verify that no notebook cell contains a large reusable implementation.
- Verify that all notebook paths are appropriate for Kaggle.
- Verify that both GPU workers are actually used during smoke training.

Run:

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q
.venv/bin/ruff check .
```

Also inspect the notebook programmatically for cell length, duplicate imports, excessive comments and oversized inline implementations.

Report the actual results.

## 12. Final standard

The resulting code should resemble a carefully maintained research-engineering repository from an experienced Applied Scientist.

It must be technically rigorous without being over-engineered.

Comments should be sparse, precise and natural.

Notebook cells should be short and purposeful.

Source modules should contain the actual implementation.

The reviewer should spend their time understanding the scientific methodology and distributed training design, not navigating unnecessary boilerplate or decorative code.

**Do not confuse more comments, more abstractions or more lines with better engineering.**
