# Repository guidance

Before changing code, tests, configuration or the Kaggle notebook, inspect the current branch and the files involved. Do not rely on remembered paths, notebook cell numbers or older copies.

For the training implementation, use [Model Training and Evaluation](docs/MODEL_TRAINING.md). For Kaggle execution and artifact handling, use [the Kaggle Run Guide](docs/KAGGLE_RUN_GUIDE.md).

Keep these practices in place:

- Trace changes through their callers, configuration, tests and notebook cells.
- Treat data preflight, training, evaluation and report generation as separate stages.
- For notebook instructions, identify a cell by its current position and a stable code anchor.
- Inspect existing run markers, checkpoints, configuration and provenance before resuming or overwriting outputs.
- Run the relevant tests, lint and notebook validation before committing.
- Do not claim GPU execution, distributed correctness, performance or model-quality results unless they were measured.
