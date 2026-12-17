# Repository instructions for coding agents

Before changing any PostRL source code, tests, configuration, Kaggle notebook, documentation or run workflow:

1. Read docs/gridrl/ENGINEERING_LESSONS_AND_GUARDRAILS.md in full.
2. Read docs/gridrl/NOTEBOOK_CODE_QUALITY.md.
3. For any Kaggle/Phase 3.1 work, read docs/gridrl/KAGGLE_RUN_GUIDE.md and docs/gridrl/PHASE3_SFT_DESIGN.md.
4. Inspect the current branch, relevant pull request, notebook and source files. Do not rely only on remembered context, an old notebook attachment, a previous summary or a guessed cell number.
5. Map each proposed change to its callers, configuration, tests and notebook cells. Search the whole repository for duplicated constants, stale assertions and old paths.
6. Separate dataset preflight, training, evaluation and report/export stages. State exactly which cell or command runs each stage and what side effects it has.
7. Run the relevant tests and notebook validation before committing. Never claim a GPU, DDP, performance or model-quality result unless it was actually measured.
8. Preserve existing run artifacts. Do not overwrite, reset or resume a training run without inspecting its markers, checkpoints, provenance and configuration.

For Kaggle notebooks, identify cells by both their current notebook position and a stable code anchor. Cell indices can change after edits. A boolean flag only gates the cell being executed; it does not automatically execute the other cells that use the same flag.

These instructions are mandatory for all future agent-assisted changes.
