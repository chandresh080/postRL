# Repository maintenance instructions

Before changing PostRL:

1. Read [Contributing](CONTRIBUTING.md), the [development guide](docs/gridrl/DEVELOPMENT_GUIDE.md), and the [code and notebook standards](docs/gridrl/CODE_STANDARDS.md).
2. Read the relevant system-design and execution guides. For model-training changes, consult [Model Training](docs/gridrl/MODEL_TRAINING.md). For Kaggle changes, consult the [Kaggle run guide](docs/gridrl/KAGGLE_RUN_GUIDE.md).
3. Inspect the current branch, relevant pull request, and current versions of affected files. Do not rely on an old notebook, previous summary, or guessed cell index.
4. Trace changes through callers, configuration, tests, scripts, and notebook cells. Search for duplicated constants, stale paths, and dependent output schemas.
5. Keep notebooks focused on orchestration. Put reusable training, evaluation, and data-processing logic in `src/gridrl/`.
6. Separate data preparation, preflight, training, evaluation, and reporting. Document commands and side effects clearly.
7. Run lint, tests, and notebook structure checks before merging. Report GPU, distributed-training, performance, and model-quality validation only when measured on the target hardware.
8. Preserve existing run artefacts. Do not overwrite, reset, or resume a run without checking its configuration, checkpoints, and provenance.

Notebook cell positions can change. Identify execution steps by their purpose and a stable code anchor, then verify the current cell index before giving instructions.
