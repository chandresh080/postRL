# Attribution and Code Provenance — PostRL

This document records code that PostRL reuses or adapts from other repositories, together
with the original source and licence. It is part of the Phase 1 audit and will be updated
as implementation proceeds.

## Policy

- PostRL is new work authored in this repository.
- Reused or adapted code remains under its original MIT licence.
- Original copyright, permission, and attribution notices must be preserved. Adapted files
  must carry a header identifying the source repository, original path, licence, and the
  nature of the modifications.
- Adapted code must not be presented as independently authored.
- If code is copied verbatim, the original MIT licence text and copyright notice must be
  retained alongside it.
- The repository's MIT licence (`/LICENSE`) is retained.

## Source repositories

Both reference repositories are attributed to the same Git identity configured in this
workspace: `cheenu080 <chandreshpandey.uip@gmail.com>`.

The repository owner confirms that both projects were originally MIT-licensed. Their
`LICENSE` files were deleted by the owner. The exact original copyright line should be
restored from the original licence text before redistribution. The absence of a current
`LICENSE` file is not evidence that the code is unlicensed.

### `Qwen-2.5-1.5B-GRPO`

- Local path: `~/sandbox/projects/Qwen-2.5-1.5B-GRPO`
- Licence: MIT (per repository owner; original `LICENSE` file deleted)
- Git state: single commit `c314674`, branch `master`
- Relevance: GRPO advantage computation, TRL integration/audit, reward parsing, seeding

| Component | Original path | Planned use in PostRL | Status |
|---|---|---|---|
| Group-normalised advantage | `src/grpo_env/algo/advantage.py` | Adapt the GRPO advantage formula `(r - mean_g) / (std_g + eps)` and its edge-case tests for the energy-allocation rewards. | Planned |
| Advantage audit hook | `src/grpo_env/algo/grpo_loop.py` | Adapt the pattern of subclassing TRL's `GRPOTrainer` and asserting a per-group advantage invariant during training. | Planned |
| Seeding helper | `src/grpo_env/utils/seeding.py` | Reuse or adapt the Python/NumPy/PyTorch/CUDA seeding helper. | Planned |
| Answer parsing and reward guard | `src/grpo_env/rewards/parsing.py`, `src/grpo_env/rewards/gsm8k_reward.py` | Adapt the idea of rejecting multiple conflicting extracted answers; replace numeric GSM8K parsing with JSON allocation parsing. | Planned |
| Test structure for advantage/reward logic | `tests/test_advantage*.py`, `tests/test_gsm8k_reward.py` | Adapt test patterns for deterministic advantage and reward behaviour. | Planned |

### `research-study`

- Local path: `~/sandbox/projects/research-study`
- Licence: MIT (per repository owner; original `LICENSE` file deleted)
- Git state: no commits; working tree only
- Relevance: T4-compatible GRPO+LoRA, strict/loose reward experiment, deterministic data
  generation, JSON grading, reward-hacking evaluation

| Component | Original path | Planned use in PostRL | Status |
|---|---|---|---|
| JSON extraction and number normalisation | `graders/grader_b.py` | Adapt the balanced-brace JSON extractor and numeric parsing helpers for the energy-allocation solution schema. | Planned |
| Strict vs loose reward pattern | `graders/grader_b.py`, `study_config.py` | Adapt the experimental-control idea of a strict deterministic reward and a deliberately permissive reward variant. | Planned |
| T4 LoRA/GRPO settings | `study_config.py` | Adapt the fp16, LoRA r=16, group-size-4, short-completion, smoke-override pattern. Re-measure on the target T4 rather than assuming the values transfer. | Planned |
| TRL reward adapter | `training/train_grpo.py` | Adapt the TRL-compatible reward-function wrapper and gold-answer alignment checks. | Planned |
| LoRA setup and guards | `training/train_grpo.py` | Adapt the trainable-parameter guard, NaN/loss guard, adapter-loaded proof, and gradient-checkpointing setup. | Planned |
| Deterministic generation and OOD audit | `data_generation/generate.py`, `data_generation/generate_b.py` | Adapt the seed-deterministic generation, disjoint train/OOD template pools, and no-leakage audit pattern. The energy task generator itself will be original. | Planned |
| Reward-hacking analysis | `evaluation/hacking_report.py` | Adapt the principle of re-scoring the same saved generations with strict and permissive graders. The energy-specific metrics will be original. | Planned |
| Tests for generators and graders | `tests/test_data_generation.py`, `tests/test_graders.py`, `tests/test_train.py` | Adapt test patterns for determinism, leakage, malformed outputs, and trainable-parameter checks. | Planned |

## Phase 3 third-party libraries

Phase 3 (QLoRA SFT) is original implementation work. It calls the following public
libraries rather than copying their source:

| Library | Licence | Use in PostRL |
|---|---|---|
| `transformers` (Hugging Face) | Apache-2.0 | `Trainer`, `TrainingArguments`, model/tokenizer loading, chat templates |
| `peft` (Hugging Face) | Apache-2.0 | LoRA adapter injection, saving, reload verification |
| `bitsandbytes` | MIT | 4-bit NF4 quantisation and FP16 compute |
| `accelerate` (Hugging Face) | Apache-2.0 | Per-rank device placement and distributed training integration |
| `torch` (PyTorch) | BSD-3-Clause | Tensor, autograd and CUDA runtime (Kaggle-provided) |
| `tokenizers`, `safetensors`, `huggingface-hub` | Apache-2.0 | Tokeniser, weight format and model download |

No upstream file from these libraries is vendored into `src/gridrl/`. Model weights for
`Qwen/Qwen2.5-1.5B-Instruct` are downloaded at runtime under the model's Apache-2.0
licence and are not redistributed by this repository. Run artefacts (adapters,
checkpoints, evaluation JSON) are generated by the user and are gitignored.

## Explicitly not reused

- No code from earlier projects in this repository's history is included or reused in the
  current working tree. PostRL follows the repository's packaging, testing, and
  reproducibility conventions but is independent implementation work.
- `PromptSeg`, `llm-drift-monitor`, and `turing-attention` are not used by PostRL.
- No upstream model weights are redistributed. The base model
  `Qwen/Qwen2.5-1.5B-Instruct` is used under its Apache-2.0 model licence and must be
  attributed in the project README.

## Required file-level notice for adapted source

Every adapted source file should begin with a notice in this form:

```text
# Adapted from <repository> (<original path>), MIT License.
# Original copyright notice: <restore the original notice here>.
# Modifications: <short description of PostRL-specific changes>.
```

The final attribution pass in Phase 6 must verify that no original notice has been removed
and that every adapted file has an accurate entry in this document.
