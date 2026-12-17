# Attribution and Third-Party Notices

This document records the external references and third-party components used by PostRL.
Update it whenever source code, model assets, or runtime dependencies are added or changed.

## Source-code provenance

PostRL's environment, solver, validator, reward functions, data pipeline, and training
orchestration are maintained in this repository. The following projects were reviewed
as research and implementation references; their source files are not vendored here:

- **Qwen-2.5-1.5B-GRPO:** reviewed for GRPO advantage calculation, reward parsing,
  trainer integration, and reproducibility patterns.
- **research-study:** reviewed for strict-versus-permissive reward experiments,
  deterministic data generation, output grading, and reward-hacking analysis.

Reviewing a repository does not grant permission to copy its code. Before adapting any
upstream implementation, verify the exact revision and its licence, preserve the original
copyright and permission notices, and document the source and modifications in the
adapted file.

## Runtime and development dependencies

| Component | Licence | Use in PostRL |
|---|---|---|
| NumPy | BSD-3-Clause | Numerical operations and deterministic data generation |
| SciPy | BSD-3-Clause | Reference linear-programming solver |
| PyYAML | MIT | Configuration loading |
| PyTorch | BSD-3-Clause | Tensor operations, autograd, and CUDA runtime |
| Transformers | Apache-2.0 | Model and tokenizer loading, chat templates, and training |
| PEFT | Apache-2.0 | LoRA adapter injection, saving, and reload verification |
| bitsandbytes | MIT | 4-bit NF4 quantisation |
| Accelerate | Apache-2.0 | Distributed training integration |
| pytest | MIT | Automated tests |
| Ruff | MIT | Linting |

No source from these libraries is copied into `src/gridrl/`. The project installs them
as dependencies or optional development/training dependencies.

## Model assets

`Qwen/Qwen2.5-1.5B-Instruct` is downloaded at runtime. Its weights are not redistributed
by this repository. Users must comply with the model's upstream licence and terms.

## File-level notices for future adaptations

Every file that incorporates adapted upstream source must include a notice identifying
the repository, original path, licence, original copyright holder, and the modifications.
Preserve upstream notices verbatim; do not replace them with a generic attribution line.

```text
Adapted from <repository> (<original path>), <licence>.
Original copyright notice: <original notice>.
Modifications: <summary of repository-specific changes>.
```
