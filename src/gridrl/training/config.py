"""Configuration objects for QLoRA supervised fine-tuning.

The experiment YAML contains a base configuration plus named execution modes
(``smoke`` and ``full``).  Selecting a mode merges only the keys that differ,
which makes switching modes a one-line change in the Kaggle notebook.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .prompts import DEFAULT_SYSTEM_PROMPT

T4_COMPUTE_DTYPE = "float16"
ALLOWED_MODES = ("smoke", "full")
_TOP_LEVEL_KEYS = frozenset(
    {
        "experiment",
        "model",
        "quantization",
        "lora",
        "data",
        "training",
        "distributed",
        "evaluation",
    }
)
# A mode override may replace any top-level section.  Dataset paths and the output
# directory are overridden through ``experiment`` so a mode only has to change the
# settings that genuinely differ between smoke and full runs.
_MODE_KEYS = _TOP_LEVEL_KEYS


class SFTConfigError(ValueError):
    """Raised when an SFT experiment configuration is malformed."""


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SFTConfigError(f"{name} must be a mapping")
    return value


def _check_keys(data: Mapping[str, Any], allowed: set[str] | frozenset[str], name: str) -> None:
    extra = sorted(set(data) - set(allowed))
    if extra:
        raise SFTConfigError(f"{name} has unexpected keys: {extra}")


def _as_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise SFTConfigError(f"{name} must be a boolean")
    return value


def _as_int(value: Any, name: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SFTConfigError(f"{name} must be an integer")
    if minimum is not None and value < minimum:
        raise SFTConfigError(f"{name} must be >= {minimum}")
    return value


def _as_float(
    value: Any,
    name: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SFTConfigError(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise SFTConfigError(f"{name} must be finite")
    if minimum is not None and result < minimum:
        raise SFTConfigError(f"{name} must be >= {minimum}")
    if maximum is not None and result > maximum:
        raise SFTConfigError(f"{name} must be <= {maximum}")
    return result


def _as_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SFTConfigError(f"{name} must be a non-empty string")
    return value.strip()


def _as_str_tuple(value: Any, name: str) -> tuple[str, ...]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)) or not value:
        raise SFTConfigError(f"{name} must be a non-empty list of strings")
    items = tuple(_as_str(item, f"{name}[{index}]") for index, item in enumerate(value))
    if len(set(items)) != len(items):
        raise SFTConfigError(f"{name} must not contain duplicates")
    return items


def _as_optional_int(value: Any, name: str, *, minimum: int = 1) -> int | None:
    if value is None:
        return None
    return _as_int(value, name, minimum=minimum)


def _deep_merge(base: Any, override: Any, name: str = "mode") -> Any:
    if isinstance(base, Mapping) and isinstance(override, Mapping):
        merged = {key: copy.deepcopy(value) for key, value in base.items()}
        for key, value in override.items():
            if key in merged:
                merged[key] = _deep_merge(merged[key], value, f"{name}.{key}")
            else:
                merged[key] = copy.deepcopy(value)
        return merged
    return copy.deepcopy(override)


def effective_global_batch_size(
    per_device_batch_size: int,
    gradient_accumulation_steps: int,
    world_size: int,
) -> int:
    """Global examples consumed per optimizer step under DDP."""
    values = (per_device_batch_size, gradient_accumulation_steps, world_size)
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in values):
        raise SFTConfigError("batch-size inputs must be positive integers")
    return per_device_batch_size * gradient_accumulation_steps * world_size


@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    seed: int
    mode: str
    output_dir: str
    dataset_config: str
    dataset_dir: str
    require_t4: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _as_str(self.name, "experiment.name"))
        object.__setattr__(self, "mode", _as_str(self.mode, "experiment.mode"))
        object.__setattr__(self, "output_dir", _as_str(self.output_dir, "experiment.output_dir"))
        object.__setattr__(
            self, "dataset_config", _as_str(self.dataset_config, "experiment.dataset_config")
        )
        object.__setattr__(
            self, "dataset_dir", _as_str(self.dataset_dir, "experiment.dataset_dir")
        )
        object.__setattr__(self, "seed", _as_int(self.seed, "experiment.seed", minimum=0))
        object.__setattr__(self, "require_t4", _as_bool(self.require_t4, "experiment.require_t4"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "seed": self.seed,
            "mode": self.mode,
            "output_dir": self.output_dir,
            "dataset_config": self.dataset_config,
            "dataset_dir": self.dataset_dir,
            "require_t4": self.require_t4,
        }


@dataclass(frozen=True)
class ModelSpec:
    model_id: str = "Qwen/Qwen2.5-1.5B-Instruct"
    revision: str = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
    trust_remote_code: bool = False
    torch_dtype: str = T4_COMPUTE_DTYPE
    device_map: str = "auto"
    attn_implementation: str = "sdpa"
    use_cache: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "model_id", _as_str(self.model_id, "model.model_id"))
        object.__setattr__(self, "revision", _as_str(self.revision, "model.revision"))
        object.__setattr__(
            self, "trust_remote_code", _as_bool(self.trust_remote_code, "model.trust_remote_code")
        )
        object.__setattr__(self, "torch_dtype", _as_str(self.torch_dtype, "model.torch_dtype"))
        object.__setattr__(self, "device_map", _as_str(self.device_map, "model.device_map"))
        object.__setattr__(
            self,
            "attn_implementation",
            _as_str(self.attn_implementation, "model.attn_implementation"),
        )
        object.__setattr__(self, "use_cache", _as_bool(self.use_cache, "model.use_cache"))
        if self.torch_dtype != T4_COMPUTE_DTYPE:
            raise SFTConfigError(
                f"T4 training requires model.torch_dtype to be {T4_COMPUTE_DTYPE!r}"
            )
        if self.attn_implementation == "flash_attention_2":
            raise SFTConfigError("flash_attention_2 is not supported by the configured training pipeline")

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "revision": self.revision,
            "trust_remote_code": self.trust_remote_code,
            "torch_dtype": self.torch_dtype,
            "device_map": self.device_map,
            "attn_implementation": self.attn_implementation,
            "use_cache": self.use_cache,
        }


@dataclass(frozen=True)
class QuantizationSpec:
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    bnb_4bit_compute_dtype: str = T4_COMPUTE_DTYPE

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "load_in_4bit", _as_bool(self.load_in_4bit, "quantization.load_in_4bit")
        )
        object.__setattr__(
            self,
            "bnb_4bit_quant_type",
            _as_str(self.bnb_4bit_quant_type, "quantization.bnb_4bit_quant_type"),
        )
        object.__setattr__(
            self,
            "bnb_4bit_use_double_quant",
            _as_bool(
                self.bnb_4bit_use_double_quant,
                "quantization.bnb_4bit_use_double_quant",
            ),
        )
        object.__setattr__(
            self,
            "bnb_4bit_compute_dtype",
            _as_str(
                self.bnb_4bit_compute_dtype,
                "quantization.bnb_4bit_compute_dtype",
            ),
        )
        if not self.load_in_4bit:
            raise SFTConfigError("QLoRA training requires quantization.load_in_4bit: true")
        if self.bnb_4bit_quant_type != "nf4":
            raise SFTConfigError("QLoRA training requires NF4 quantisation")
        if not self.bnb_4bit_use_double_quant:
            raise SFTConfigError("QLoRA training requires double quantisation")
        if self.bnb_4bit_compute_dtype != T4_COMPUTE_DTYPE:
            raise SFTConfigError(
                "T4 training requires FP16 compute: bnb_4bit_compute_dtype must be 'float16'"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "load_in_4bit": self.load_in_4bit,
            "bnb_4bit_quant_type": self.bnb_4bit_quant_type,
            "bnb_4bit_use_double_quant": self.bnb_4bit_use_double_quant,
            "bnb_4bit_compute_dtype": self.bnb_4bit_compute_dtype,
        }


@dataclass(frozen=True)
class LoraSpec:
    r: int = 8
    alpha: int = 16
    dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    task_type: str = "CAUSAL_LM"
    bias: str = "none"

    def __post_init__(self) -> None:
        object.__setattr__(self, "r", _as_int(self.r, "lora.r", minimum=1))
        object.__setattr__(self, "alpha", _as_int(self.alpha, "lora.alpha", minimum=1))
        object.__setattr__(
            self, "dropout", _as_float(self.dropout, "lora.dropout", minimum=0.0, maximum=0.99)
        )
        object.__setattr__(
            self, "target_modules", _as_str_tuple(self.target_modules, "lora.target_modules")
        )
        object.__setattr__(self, "task_type", _as_str(self.task_type, "lora.task_type"))
        object.__setattr__(self, "bias", _as_str(self.bias, "lora.bias"))
        if self.task_type != "CAUSAL_LM":
            raise SFTConfigError("lora.task_type must be 'CAUSAL_LM'")
        if self.bias not in {"none", "all", "lora_only"}:
            raise SFTConfigError("lora.bias must be one of none, all, lora_only")

    def to_dict(self) -> dict[str, Any]:
        return {
            "r": self.r,
            "alpha": self.alpha,
            "dropout": self.dropout,
            "target_modules": list(self.target_modules),
            "task_type": self.task_type,
            "bias": self.bias,
        }


@dataclass(frozen=True)
class DataSpec:
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    max_seq_length: int = 512
    max_prompt_tokens: int = 384
    max_completion_tokens: int = 128
    filter_overlong: bool = True
    max_filtered_fraction: float = 0.05
    train_split: str = "train"
    validation_split: str = "validation"

    def __post_init__(self) -> None:
        object.__setattr__(self, "system_prompt", _as_str(self.system_prompt, "data.system_prompt"))
        object.__setattr__(
            self, "max_seq_length", _as_int(self.max_seq_length, "data.max_seq_length", minimum=1)
        )
        object.__setattr__(
            self,
            "max_prompt_tokens",
            _as_int(self.max_prompt_tokens, "data.max_prompt_tokens", minimum=1),
        )
        object.__setattr__(
            self,
            "max_completion_tokens",
            _as_int(self.max_completion_tokens, "data.max_completion_tokens", minimum=1),
        )
        object.__setattr__(
            self, "filter_overlong", _as_bool(self.filter_overlong, "data.filter_overlong")
        )
        object.__setattr__(
            self,
            "max_filtered_fraction",
            _as_float(
                self.max_filtered_fraction,
                "data.max_filtered_fraction",
                minimum=0.0,
                maximum=1.0,
            ),
        )
        object.__setattr__(self, "train_split", _as_str(self.train_split, "data.train_split"))
        object.__setattr__(
            self,
            "validation_split",
            _as_str(self.validation_split, "data.validation_split"),
        )
        if self.train_split == self.validation_split:
            raise SFTConfigError("data.train_split and data.validation_split must differ")
        if self.max_prompt_tokens + self.max_completion_tokens > self.max_seq_length:
            raise SFTConfigError(
                "data.max_prompt_tokens + data.max_completion_tokens must not exceed "
                "data.max_seq_length"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "system_prompt": self.system_prompt,
            "max_seq_length": self.max_seq_length,
            "max_prompt_tokens": self.max_prompt_tokens,
            "max_completion_tokens": self.max_completion_tokens,
            "filter_overlong": self.filter_overlong,
            "max_filtered_fraction": self.max_filtered_fraction,
            "train_split": self.train_split,
            "validation_split": self.validation_split,
        }


@dataclass(frozen=True)
class TrainingSpec:
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    learning_rate: float = 1e-4
    num_train_epochs: float = 2.0
    max_steps: int = -1
    weight_decay: float = 0.0
    warmup_ratio: float = 0.03
    max_grad_norm: float = 0.3
    lr_scheduler_type: str = "cosine"
    optim: str = "adamw_torch"
    fp16: bool = True
    bf16: bool = False
    gradient_checkpointing: bool = True
    logging_steps: int = 10
    eval_steps: int = 50
    save_steps: int = 50
    save_total_limit: int = 3
    dataloader_num_workers: int = 2
    seed: int = 20260214
    resume_from_checkpoint: str | bool | None = None
    strict_reload_check: bool = True
    probe_forward_backward: bool = True

    def __post_init__(self) -> None:
        for name in (
            "per_device_train_batch_size",
            "per_device_eval_batch_size",
            "gradient_accumulation_steps",
            "logging_steps",
            "eval_steps",
            "save_steps",
            "save_total_limit",
        ):
            object.__setattr__(
                self, name, _as_int(getattr(self, name), f"training.{name}", minimum=1)
            )
        object.__setattr__(
            self,
            "learning_rate",
            _as_float(self.learning_rate, "training.learning_rate", minimum=1e-8),
        )
        object.__setattr__(
            self,
            "num_train_epochs",
            _as_float(self.num_train_epochs, "training.num_train_epochs", minimum=0.01),
        )
        object.__setattr__(
            self, "max_steps", _as_int(self.max_steps, "training.max_steps", minimum=-1)
        )
        if self.max_steps == 0:
            raise SFTConfigError("training.max_steps must be -1 or a positive integer")
        object.__setattr__(
            self,
            "weight_decay",
            _as_float(self.weight_decay, "training.weight_decay", minimum=0.0),
        )
        object.__setattr__(
            self,
            "warmup_ratio",
            _as_float(self.warmup_ratio, "training.warmup_ratio", minimum=0.0, maximum=1.0),
        )
        object.__setattr__(
            self,
            "max_grad_norm",
            _as_float(self.max_grad_norm, "training.max_grad_norm", minimum=1e-8),
        )
        object.__setattr__(
            self,
            "lr_scheduler_type",
            _as_str(self.lr_scheduler_type, "training.lr_scheduler_type"),
        )
        object.__setattr__(self, "optim", _as_str(self.optim, "training.optim"))
        object.__setattr__(self, "fp16", _as_bool(self.fp16, "training.fp16"))
        object.__setattr__(self, "bf16", _as_bool(self.bf16, "training.bf16"))
        object.__setattr__(
            self,
            "gradient_checkpointing",
            _as_bool(self.gradient_checkpointing, "training.gradient_checkpointing"),
        )
        object.__setattr__(
            self,
            "dataloader_num_workers",
            _as_int(
                self.dataloader_num_workers,
                "training.dataloader_num_workers",
                minimum=0,
            ),
        )
        object.__setattr__(self, "seed", _as_int(self.seed, "training.seed", minimum=0))
        object.__setattr__(
            self,
            "strict_reload_check",
            _as_bool(self.strict_reload_check, "training.strict_reload_check"),
        )
        object.__setattr__(
            self,
            "probe_forward_backward",
            _as_bool(self.probe_forward_backward, "training.probe_forward_backward"),
        )
        self._validate_resume(self.resume_from_checkpoint)
        if not self.fp16:
            raise SFTConfigError("T4 training requires training.fp16: true")
        if self.bf16:
            raise SFTConfigError("T4 training requires training.bf16: false")
        if not self.gradient_checkpointing:
            raise SFTConfigError("Configured training requires training.gradient_checkpointing: true")

    @staticmethod
    def _validate_resume(value: str | bool | None) -> None:
        if value is None or isinstance(value, bool):
            return
        if not isinstance(value, str) or not value.strip():
            raise SFTConfigError(
                "training.resume_from_checkpoint must be null, a boolean, 'auto', or a path"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "per_device_train_batch_size": self.per_device_train_batch_size,
            "per_device_eval_batch_size": self.per_device_eval_batch_size,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "learning_rate": self.learning_rate,
            "num_train_epochs": self.num_train_epochs,
            "max_steps": self.max_steps,
            "weight_decay": self.weight_decay,
            "warmup_ratio": self.warmup_ratio,
            "max_grad_norm": self.max_grad_norm,
            "lr_scheduler_type": self.lr_scheduler_type,
            "optim": self.optim,
            "fp16": self.fp16,
            "bf16": self.bf16,
            "gradient_checkpointing": self.gradient_checkpointing,
            "logging_steps": self.logging_steps,
            "eval_steps": self.eval_steps,
            "save_steps": self.save_steps,
            "save_total_limit": self.save_total_limit,
            "dataloader_num_workers": self.dataloader_num_workers,
            "seed": self.seed,
            "resume_from_checkpoint": self.resume_from_checkpoint,
            "strict_reload_check": self.strict_reload_check,
            "probe_forward_backward": self.probe_forward_backward,
        }


@dataclass(frozen=True)
class DistributedSpec:
    """Distributed execution policy.

    ``enabled`` is false for the original single-GPU fallback.  The dual-T4
    configuration enables two-process NCCL DDP while keeping the effective
    global batch size at eight.
    """

    enabled: bool = False
    backend: str = "nccl"
    world_size: int = 1
    ddp_find_unused_parameters: bool = False
    effective_batch_size: int = 8

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "enabled", _as_bool(self.enabled, "distributed.enabled")
        )
        object.__setattr__(
            self, "backend", _as_str(self.backend, "distributed.backend")
        )
        object.__setattr__(
            self,
            "world_size",
            _as_int(self.world_size, "distributed.world_size", minimum=1),
        )
        object.__setattr__(
            self,
            "ddp_find_unused_parameters",
            _as_bool(
                self.ddp_find_unused_parameters,
                "distributed.ddp_find_unused_parameters",
            ),
        )
        object.__setattr__(
            self,
            "effective_batch_size",
            _as_int(
                self.effective_batch_size,
                "distributed.effective_batch_size",
                minimum=1,
            ),
        )
        if self.backend != "nccl":
            raise SFTConfigError("Distributed training requires the NCCL backend")
        if self.enabled:
            if self.world_size < 2:
                raise SFTConfigError(
                    "distributed.world_size must be at least 2 when distributed.enabled is true"
                )
            if self.ddp_find_unused_parameters:
                raise SFTConfigError(
                    "DDP must set ddp_find_unused_parameters=false for this LoRA setup"
                )
        elif self.world_size != 1:
            raise SFTConfigError(
                "distributed.world_size must be 1 when distributed.enabled is false"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "backend": self.backend,
            "world_size": self.world_size,
            "ddp_find_unused_parameters": self.ddp_find_unused_parameters,
            "effective_batch_size": self.effective_batch_size,
        }


@dataclass(frozen=True)
class EvaluationSpec:
    max_new_tokens: int = 192
    batch_size: int = 1
    do_sample: bool = False
    num_beams: int = 1
    max_examples_per_split: int | None = None
    splits: tuple[str, ...] = ("test", "ood_test")
    overwrite: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "max_new_tokens", _as_int(self.max_new_tokens, "evaluation.max_new_tokens")
        )
        object.__setattr__(
            self, "batch_size", _as_int(self.batch_size, "evaluation.batch_size", minimum=1)
        )
        object.__setattr__(
            self, "do_sample", _as_bool(self.do_sample, "evaluation.do_sample")
        )
        object.__setattr__(
            self, "num_beams", _as_int(self.num_beams, "evaluation.num_beams", minimum=1)
        )
        object.__setattr__(
            self,
            "max_examples_per_split",
            _as_optional_int(
                self.max_examples_per_split,
                "evaluation.max_examples_per_split",
            ),
        )
        object.__setattr__(
            self, "splits", _as_str_tuple(self.splits, "evaluation.splits")
        )
        object.__setattr__(
            self, "overwrite", _as_bool(self.overwrite, "evaluation.overwrite")
        )
        if self.do_sample:
            raise SFTConfigError("Evaluation requires greedy decoding: evaluation.do_sample must be false")
        if self.num_beams != 1:
            raise SFTConfigError("Evaluation requires greedy decoding: evaluation.num_beams must be 1")

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_new_tokens": self.max_new_tokens,
            "batch_size": self.batch_size,
            "do_sample": self.do_sample,
            "num_beams": self.num_beams,
            "max_examples_per_split": self.max_examples_per_split,
            "splits": list(self.splits),
            "overwrite": self.overwrite,
        }


@dataclass(frozen=True)
class SFTExperimentConfig:
    experiment: ExperimentSpec
    model: ModelSpec
    quantization: QuantizationSpec
    lora: LoraSpec
    data: DataSpec
    training: TrainingSpec
    distributed: DistributedSpec
    evaluation: EvaluationSpec

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment": self.experiment.to_dict(),
            "model": self.model.to_dict(),
            "quantization": self.quantization.to_dict(),
            "lora": self.lora.to_dict(),
            "data": self.data.to_dict(),
            "training": self.training.to_dict(),
            "distributed": self.distributed.to_dict(),
            "evaluation": self.evaluation.to_dict(),
        }

    def resolve_paths(self, project_root: str | Path) -> tuple[Path, Path, Path]:
        """Resolve dataset-config, dataset and output paths against a project root."""
        root = Path(project_root)
        dataset_config = Path(self.experiment.dataset_config)
        dataset_dir = Path(self.experiment.dataset_dir)
        output_dir = Path(self.experiment.output_dir)
        if not dataset_config.is_absolute():
            dataset_config = root / dataset_config
        if not dataset_dir.is_absolute():
            dataset_dir = root / dataset_dir
        if not output_dir.is_absolute():
            output_dir = root / output_dir
        return dataset_config, dataset_dir, output_dir


def _parse_experiment(raw: Mapping[str, Any]) -> ExperimentSpec:
    allowed = {
        "name",
        "seed",
        "mode",
        "output_dir",
        "dataset_config",
        "dataset_dir",
        "require_t4",
    }
    _check_keys(raw, allowed, "experiment")
    return ExperimentSpec(
        name=raw.get("name", "postrl-sft"),
        seed=raw.get("seed", 20260214),
        mode=raw.get("mode", "smoke"),
        output_dir=raw.get("output_dir", "/kaggle/working/postrl_artifacts/single_smoke_v3"),
        dataset_config=raw.get("dataset_config", "configs/gridrl/sft_smoke_v3.yaml"),
        dataset_dir=raw.get("dataset_dir", "/kaggle/working/postrl_data/single_smoke_v3"),
        require_t4=raw.get("require_t4", True),
    )


def _parse_model(raw: Mapping[str, Any]) -> ModelSpec:
    _check_keys(
        raw,
        {
            "model_id",
            "revision",
            "trust_remote_code",
            "torch_dtype",
            "device_map",
            "attn_implementation",
            "use_cache",
        },
        "model",
    )
    return ModelSpec(**dict(raw))


def _parse_quantization(raw: Mapping[str, Any]) -> QuantizationSpec:
    _check_keys(
        raw,
        {
            "load_in_4bit",
            "bnb_4bit_quant_type",
            "bnb_4bit_use_double_quant",
            "bnb_4bit_compute_dtype",
        },
        "quantization",
    )
    return QuantizationSpec(**dict(raw))


def _parse_lora(raw: Mapping[str, Any]) -> LoraSpec:
    _check_keys(
        raw,
        {"r", "alpha", "dropout", "target_modules", "task_type", "bias"},
        "lora",
    )
    return LoraSpec(**dict(raw))


def _parse_data(raw: Mapping[str, Any]) -> DataSpec:
    _check_keys(
        raw,
        {
            "system_prompt",
            "max_seq_length",
            "max_prompt_tokens",
            "max_completion_tokens",
            "filter_overlong",
            "max_filtered_fraction",
            "train_split",
            "validation_split",
        },
        "data",
    )
    return DataSpec(**dict(raw))


def _parse_training(raw: Mapping[str, Any], seed: int) -> TrainingSpec:
    _check_keys(
        raw,
        {
            "per_device_train_batch_size",
            "per_device_eval_batch_size",
            "gradient_accumulation_steps",
            "learning_rate",
            "num_train_epochs",
            "max_steps",
            "weight_decay",
            "warmup_ratio",
            "max_grad_norm",
            "lr_scheduler_type",
            "optim",
            "fp16",
            "bf16",
            "gradient_checkpointing",
            "logging_steps",
            "eval_steps",
            "save_steps",
            "save_total_limit",
            "dataloader_num_workers",
            "seed",
            "resume_from_checkpoint",
            "strict_reload_check",
            "probe_forward_backward",
        },
        "training",
    )
    values = dict(raw)
    values.setdefault("seed", seed)
    return TrainingSpec(**values)


def _parse_distributed(raw: Mapping[str, Any]) -> DistributedSpec:
    _check_keys(
        raw,
        {
            "enabled",
            "backend",
            "world_size",
            "ddp_find_unused_parameters",
            "effective_batch_size",
        },
        "distributed",
    )
    return DistributedSpec(**dict(raw))


def _parse_evaluation(raw: Mapping[str, Any]) -> EvaluationSpec:
    _check_keys(
        raw,
        {
            "max_new_tokens",
            "batch_size",
            "do_sample",
            "num_beams",
            "max_examples_per_split",
            "splits",
            "overwrite",
        },
        "evaluation",
    )
    return EvaluationSpec(**dict(raw))


def parse_sft_config(data: Mapping[str, Any], *, mode: str | None = None) -> SFTExperimentConfig:
    """Parse a full SFT experiment mapping, applying an optional mode override."""
    raw = _mapping(data, "config")
    _check_keys(raw, _TOP_LEVEL_KEYS, "config")
    experiment_raw = _mapping(raw.get("experiment", {}), "experiment")
    modes = experiment_raw.get("modes", {})
    if modes is None:
        modes = {}
    if not isinstance(modes, Mapping):
        raise SFTConfigError("experiment.modes must be a mapping")
    for mode_name, override in modes.items():
        if not isinstance(mode_name, str) or not mode_name.strip():
            raise SFTConfigError("experiment.modes keys must be non-empty strings")
        override_map = _mapping(override, f"experiment.modes.{mode_name}")
        _check_keys(override_map, _MODE_KEYS, f"experiment.modes.{mode_name}")

    selected_mode = mode or experiment_raw.get("mode", "smoke")
    selected_mode = _as_str(selected_mode, "experiment.mode")
    if selected_mode not in modes:
        available = sorted(modes)
        raise SFTConfigError(
            f"unknown mode {selected_mode!r}; available modes: {available}"
        )

    base = copy.deepcopy(dict(raw))
    base_experiment = base.setdefault("experiment", {})
    base_experiment.pop("modes", None)
    merged = _deep_merge(base, modes[selected_mode], name=f"modes.{selected_mode}")
    merged_experiment = _mapping(merged.get("experiment"), "experiment")
    merged_experiment["mode"] = selected_mode

    experiment = _parse_experiment(merged_experiment)
    model = _parse_model(_mapping(merged.get("model", {}), "model"))
    quantization = _parse_quantization(
        _mapping(merged.get("quantization", {}), "quantization")
    )
    lora = _parse_lora(_mapping(merged.get("lora", {}), "lora"))
    data_spec = _parse_data(_mapping(merged.get("data", {}), "data"))
    training = _parse_training(_mapping(merged.get("training", {}), "training"), experiment.seed)
    distributed = _parse_distributed(
        _mapping(merged.get("distributed", {}), "distributed")
    )
    evaluation = _parse_evaluation(_mapping(merged.get("evaluation", {}), "evaluation"))
    return SFTExperimentConfig(
        experiment=experiment,
        model=model,
        quantization=quantization,
        lora=lora,
        data=data_spec,
        training=training,
        distributed=distributed,
        evaluation=evaluation,
    )


def load_sft_config(
    path: str | Path,
    *,
    mode: str | None = None,
) -> SFTExperimentConfig:
    """Load and validate an SFT experiment YAML file."""
    with open(path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, Mapping):
        raise SFTConfigError("SFT config must be a YAML mapping")
    return parse_sft_config(data, mode=mode)
