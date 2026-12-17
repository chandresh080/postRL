# Contributing

PostRL welcomes focused improvements to the environment, reward evaluation, model
training, and reproducibility tooling. Changes should be easy to review, test, and
reproduce.

## Development setup

The project targets Python 3.11. From the repository root:

```bash
python -m pip install -e ".[dev]"
```

## Checks

Run the same checks used by continuous integration before opening a pull request:

```bash
make check
```

The test suite is designed to run on CPU. It covers the task schema, solver, independent
validator, data generation, reward functions, training configuration, and packaging
contracts. GPU-dependent training and inference checks must be run on the target Kaggle
runtime; passing CI does not establish CUDA, NCCL, throughput, or model-quality results.

## Code and documentation

Keep changes scoped to one concern. Prefer clear functions and explicit interfaces over
additional abstraction. Add comments when they explain a non-obvious decision, invariant,
or limitation; do not narrate straightforward code. Public functions and classes should
have concise docstrings where their purpose or contract is not clear from the signature.

Keep model loading, training, evaluation, and filesystem operations in reusable modules
under `src/gridrl/`. Notebooks should orchestrate those modules rather than duplicate
their implementation.

Update tests and relevant documentation when behaviour, configuration, output schemas,
or supported execution paths change. Do not commit generated datasets, model weights,
adapters, checkpoints, credentials, or run artefacts.

## Pull requests

A pull request should explain the problem being addressed, the implementation choice,
and any compatibility implications. Include the commands or notebook checks performed,
and distinguish CPU test coverage from validation on GPU hardware. Keep the diff focused
and remove temporary diagnostics before merging.
