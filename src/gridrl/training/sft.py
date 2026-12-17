"""End-to-end QLoRA supervised fine-tuning for PostRL Phase 3.

The pipeline supports the original single-GPU T4 fallback and genuine two-GPU
NCCL DDP.  Both paths use 4-bit NF4 base weights, LoRA adapters, completion-only
loss and ``transformers.Trainer``.  No RL, TRL, DeepSpeed, Ray, vLLM or manual
DDP wrapping is involved.
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import math
import os
import shutil
import time
from collections.abc import Callable, Mapping
from contextlib import suppress
from pathlib import Path
from typing import Any

from ..config import GeneratorConfig
from ..data.generate import generate_dataset
from ..data.leakage import check_leakage
from ..utils.reproducibility import seed_everything
from .config import (
    SFTExperimentConfig,
    effective_global_batch_size,
    load_sft_config,
)
from .modeling import (
    DependencyError,
    DistributedContext,
    _checkpoint_has_resume_state,
    checksums_match,
    collect_environment,
    destroy_process_group,
    device_map_for_context,
    distributed_preflight,
    gather_checksums,
    generate_greedy_ids,
    gradient_checksum,
    initialize_distributed,
    inject_lora,
    load_base_model,
    load_tokenizer,
    measure_vram,
    parameter_checksum,
    parameter_delta_norm,
    preflight,
    release_model,
    reload_adapter_check,
    resolve_resume_checkpoint,
    run_forward_backward_probe,
    save_adapter,
    snapshot_trainable,
)
from .sft_data import (
    SFTDataCollator,
    TokenizedSFTDataset,
    load_split_records,
    prepare_sft_examples,
)


class SFTError(RuntimeError):
    """Raised when the Phase 3 training pipeline cannot complete safely."""


def _require_training_stack() -> None:
    missing: list[str] = []
    for name in ("torch", "transformers", "peft", "bitsandbytes", "accelerate"):
        try:
            importlib.import_module(name)
        except ImportError:
            missing.append(name)
    if missing:
        raise DependencyError(
            "Phase 3 training requires the optional GPU stack; missing: "
            + ", ".join(missing)
            + ". Install requirements-gridrl-sft.txt on the Kaggle T4 runtime."
        )


def resolve_project_root(config_path: str | Path, project_root: str | Path | None) -> Path:
    if project_root is not None:
        return Path(project_root)
    resolved = Path(config_path).resolve()
    # configs/gridrl/sft_experiment.yaml -> repository root
    return resolved.parents[2]


def resolve_training_paths(
    config: SFTExperimentConfig,
    project_root: str | Path,
    *,
    dataset_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> tuple[Path, Path, Path]:
    """Resolve config paths while honouring writable Kaggle overrides.

    Overrides are used verbatim and are never rebased beneath ``project_root``,
    which keeps generated datasets out of the read-only ``/kaggle/input`` mount.
    """
    dataset_config_path, configured_dataset, configured_output = config.resolve_paths(
        project_root
    )
    resolved_dataset = (
        Path(dataset_dir) if dataset_dir is not None else configured_dataset
    )
    resolved_output = Path(output_dir) if output_dir is not None else configured_output
    return dataset_config_path, resolved_dataset, resolved_output


def compute_source_fingerprint(project_root: str | Path) -> dict[str, Any]:
    """Hash the code/config inputs that determine a training run.

    Generated data and run outputs are intentionally excluded. Including the
    source paths as well as their bytes makes additions, removals and edits
    invalidate checkpoint reuse.
    """
    root = Path(project_root).resolve()
    selected: list[Path] = []
    for directory, suffixes in (
        ("src", {".py"}),
        ("scripts", {".py"}),
        ("configs", {".yaml", ".yml"}),
    ):
        base = root / directory
        if not base.is_dir():
            raise SFTError(f"training source directory is missing: {base}")
        for path in base.rglob("*"):
            if path.is_symlink():
                raise SFTError(f"training source tree contains a symlink: {path}")
            if path.is_file() and path.suffix.lower() in suffixes:
                selected.append(path)

    for relative in (
        "pyproject.toml",
        "requirements-gridrl-sft.txt",
        "notebooks/kaggle/postrl-v3.ipynb",
    ):
        path = root / relative
        if path.is_symlink():
            raise SFTError(f"training source tree contains a symlink: {path}")
        if path.is_file():
            selected.append(path)

    selected = sorted(set(selected), key=lambda path: path.relative_to(root).as_posix())
    if not selected:
        raise SFTError(f"no fingerprintable training source files found under {root}")

    digest = hashlib.sha256()
    for path in selected:
        relative = path.relative_to(root).as_posix().encode("utf-8")
        payload = path.read_bytes()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)

    return {"sha256": digest.hexdigest(), "file_count": len(selected)}


def runtime_fingerprint(environment: Mapping[str, Any]) -> dict[str, Any]:
    """Select runtime fields that must remain identical when resuming a run."""
    packages = environment.get("packages")
    if not isinstance(packages, Mapping):
        raise SFTError("runtime package provenance is missing")
    return {
        "python_version": environment.get("python_version"),
        "platform": environment.get("platform"),
        "cuda_available": environment.get("cuda_available"),
        "cuda_version": environment.get("cuda_version"),
        "cudnn_version": environment.get("cudnn_version"),
        "gpu_count": environment.get("gpu_count"),
        "packages": dict(packages),
    }


def _validate_resume_provenance(
    output_dir: str | Path,
    checkpoint: str | Path,
    config: SFTExperimentConfig,
    dataset_manifest: Mapping[str, Any],
    source_fingerprint: Mapping[str, Any],
    environment: Mapping[str, Any],
) -> None:
    """Refuse to resume a checkpoint under different config or dataset provenance."""
    output = Path(output_dir).resolve()
    checkpoint_path = Path(checkpoint).resolve()
    checkpoint_root = (output / "checkpoints").resolve()

    try:
        checkpoint_path.relative_to(checkpoint_root)
    except ValueError as exc:
        raise SFTError(
            "resume checkpoint must belong to this run's output/checkpoints directory"
        ) from exc
    if (
        checkpoint_path == checkpoint_root
        or checkpoint_path.parent != checkpoint_root
        or not checkpoint_path.is_dir()
    ):
        raise SFTError(
            f"resume path is not a direct child of the run checkpoint directory: {checkpoint_path}"
        )
    expected_world_size = (
        config.distributed.world_size if config.distributed.enabled else 1
    )
    if not _checkpoint_has_resume_state(
        checkpoint_path,
        expected_world_size,
        require_scaler=config.training.fp16,
    ):
        required_state = (
            "adapter config/weights, optimizer, scheduler, Trainer state, "
            "per-rank RNG, and FP16 scaler state when FP16 is enabled"
        )
        raise SFTError(
            "resume checkpoint is incomplete: expected " + required_state
        )

    suffix = checkpoint_path.name.removeprefix("checkpoint-")
    try:
        checkpoint_step = int(suffix)
        trainer_state = json.loads(
            (checkpoint_path / "trainer_state.json").read_text(encoding="utf-8")
        )
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        raise SFTError(
            f"resume checkpoint has invalid step metadata: {checkpoint_path}"
        ) from exc
    if not isinstance(trainer_state, dict):
        raise SFTError("resume checkpoint trainer_state.json is not an object")
    global_step = trainer_state.get("global_step")
    max_steps = trainer_state.get("max_steps")
    if (
        type(global_step) is not int
        or type(max_steps) is not int
        or global_step != checkpoint_step
        or global_step <= 0
        or max_steps <= 0
    ):
        raise SFTError(
            "resume checkpoint trainer state does not match its directory step "
            f"or has an invalid training schedule: {checkpoint_path}"
        )
    if global_step >= max_steps:
        raise SFTError(
            "resume checkpoint already reached its configured final optimizer step; "
            "use the completed run artifacts or start a fresh output directory"
        )
    if config.training.max_steps > 0 and max_steps != config.training.max_steps:
        raise SFTError(
            "resume checkpoint max_steps differs from the fixed training schedule "
            f"(expected {config.training.max_steps}, found {max_steps})"
        )

    config_path = output / "config.json"
    dataset_audit_path = output / "dataset_audit.json"
    source_path = output / "source_fingerprint.json"
    environment_path = output / "environment.json"
    if not all(path.is_file() for path in (
        config_path, dataset_audit_path, source_path, environment_path
    )):
        raise SFTError(
            "cannot verify checkpoint provenance: config, dataset, source or "
            "runtime metadata is missing; use a fresh output directory"
        )

    saved_source = json.loads(source_path.read_text(encoding="utf-8"))
    if (
        not isinstance(saved_source, Mapping)
        or dict(saved_source) != dict(source_fingerprint)
    ):
        raise SFTError(
            "checkpoint source fingerprint differs from the current code/config; "
            "resume only with the original source archive or use a fresh output directory"
        )

    saved_environment = json.loads(environment_path.read_text(encoding="utf-8"))
    if not isinstance(saved_environment, Mapping) or (
        runtime_fingerprint(saved_environment) != runtime_fingerprint(environment)
    ):
        raise SFTError(
            "checkpoint runtime environment differs from the original run; "
            "restore the original Python/CUDA/package versions or use a fresh output directory"
        )

    saved_config = json.loads(config_path.read_text(encoding="utf-8"))
    expected_config = config.to_dict()
    if not isinstance(saved_config, dict):
        raise SFTError("previous config.json is not a valid configuration object")

    # The resume selector chooses a checkpoint; it is not a training hyperparameter.
    for payload in (saved_config, expected_config):
        training = payload.get("training")
        if isinstance(training, dict):
            training.pop("resume_from_checkpoint", None)
    if saved_config != expected_config:
        raise SFTError(
            "checkpoint training configuration differs from the current config; "
            "resume only with the original configuration or use a fresh output directory"
        )

    previous_audit = json.loads(dataset_audit_path.read_text(encoding="utf-8"))
    previous_manifest = (
        previous_audit.get("manifest") if isinstance(previous_audit, dict) else None
    )
    if (
        not isinstance(previous_manifest, Mapping)
        or not isinstance(dataset_manifest, Mapping)
        or dict(previous_manifest) != dict(dataset_manifest)
    ):
        raise SFTError(
            "checkpoint dataset manifest differs from the current dataset; "
            "resume only with the original dataset or use a fresh output directory"
        )


def _write_json(path: Path, payload: Any, *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise SFTError(
            f"refusing to overwrite existing artefact {path}; pass overwrite=True "
            "or choose a fresh output directory"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _clear_fresh_training_state(output_dir: str | Path) -> None:
    """Remove prior training state without unlinking the active launcher logs.

    A fresh overwrite must not leave older Trainer checkpoints available to a
    later automatic resume request. Keep launch.log/launch.json intact because
    the parent torchrun launcher owns those files.
    """
    output = Path(output_dir)
    for name in ("checkpoints", "adapter"):
        path = output / name
        if path.is_symlink() or path.is_file():
            path.unlink()
        elif path.is_dir():
            shutil.rmtree(path)

    stale_files = (
        "config.json",
        "environment.json",
        "hardware.json",
        "dataset_audit.json",
        "source_fingerprint.json",
        "data_stats.json",
        "distributed.json",
        "lora_report.json",
        "probe.json",
        "gradient_audit.json",
        "parameter_delta.json",
        "adapter_files.json",
        "adapter_reload.json",
        "vram.json",
        "run_complete.json",
        "run_failed.json",
    )
    for name in stale_files:
        (output / name).unlink(missing_ok=True)


def write_rank_zero_json(
    path: Path,
    payload: Any,
    *,
    context: DistributedContext,
    overwrite: bool,
) -> None:
    """Shared artefacts are owned by rank zero; other ranks never write them."""
    if context.is_main_process:
        _write_json(path, payload, overwrite=overwrite)


def ensure_dataset(
    dataset_config_path: str | Path,
    dataset_dir: str | Path,
    *,
    regenerate: bool = False,
) -> dict[str, Any]:
    """Generate the configured dataset if it is absent, then audit it."""
    dataset_dir = Path(dataset_dir)
    config_path = Path(dataset_config_path)
    if not config_path.exists():
        raise SFTError(f"dataset config does not exist: {config_path}")
    from ..data.dataset import (
        DATASET_SCHEMA_VERSION,
        PROMPT_VERSION,
        build_target,
        read_jsonl,
        render_prompt,
    )

    generator_config = GeneratorConfig.from_yaml(config_path)
    expected = {
        name: dataset_dir / f"{name}.jsonl" for name in generator_config.splits
    }
    metadata_path = dataset_dir / "dataset_meta.json"
    existing = [path.exists() for path in [*expected.values(), metadata_path]]
    generated = False
    if regenerate or not any(existing):
        bundle = generate_dataset(generator_config)
        bundle.write(dataset_dir)
        generated = True
    elif not all(existing):
        raise SFTError(
            "dataset is incomplete; refusing to silently reuse or overwrite it. "
            "Pass regenerate_dataset=True to rebuild the full dataset."
        )

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    manifest = metadata.get("manifest")
    if not isinstance(manifest, dict):
        raise SFTError("dataset manifest is missing; regenerate the dataset explicitly")
    config_payload = json.dumps(
        generator_config.to_dict(), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    config_hash = hashlib.sha256(config_payload).hexdigest()
    if manifest.get("schema_version") != DATASET_SCHEMA_VERSION:
        raise SFTError("dataset schema version is stale; regenerate the dataset")
    if manifest.get("prompt_version") != PROMPT_VERSION:
        raise SFTError("dataset prompt version is stale; regenerate the dataset")
    if manifest.get("config_sha256") != config_hash:
        raise SFTError("dataset generator config has changed; regenerate the dataset")

    split_manifest = manifest.get("split_files")
    if not isinstance(split_manifest, dict) or set(split_manifest) != set(expected):
        raise SFTError("dataset manifest split list does not match the configured splits")

    records = []
    for split_name, path in expected.items():
        entry = split_manifest[split_name]
        if not isinstance(entry, dict) or entry.get("path") != path.name:
            raise SFTError(f"invalid dataset manifest entry for split {split_name!r}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != entry.get("sha256"):
            raise SFTError(f"dataset split {split_name!r} hash does not match its manifest")
        split_records = read_jsonl(path)
        if len(split_records) != generator_config.splits[split_name].size:
            raise SFTError(f"dataset split {split_name!r} has an unexpected record count")
        if len(split_records) != entry.get("count"):
            raise SFTError(f"dataset split {split_name!r} count does not match its manifest")
        for record in split_records:
            if record.task.split != split_name:
                raise SFTError(
                    f"{record.task.task_id}: expected split {split_name!r}, "
                    f"got {record.task.split!r}"
                )
            if record.prompt != render_prompt(record.task):
                raise SFTError(f"{record.task.task_id}: prompt is stale or non-canonical")
            if record.target != build_target(record.task, record.reference):
                raise SFTError(f"{record.task.task_id}: target does not match its reference")
        records.extend(split_records)

    audit = check_leakage(records)
    if not audit.is_clean:
        raise SFTError(
            "dataset leakage audit failed: " + json.dumps(audit.to_dict(), sort_keys=True)
        )
    return {"generated": generated, "manifest": manifest, "audit": audit.to_dict()}


def build_training_arguments(config: SFTExperimentConfig, output_dir: str | Path) -> Any:
    """Build ``TrainingArguments`` with the pinned PostRL settings."""
    from transformers import TrainingArguments

    training = config.training
    checkpoint_dir = Path(output_dir) / "checkpoints"
    kwargs: dict[str, Any] = {
        "output_dir": str(checkpoint_dir),
        "run_name": config.experiment.name,
        "per_device_train_batch_size": training.per_device_train_batch_size,
        "per_device_eval_batch_size": training.per_device_eval_batch_size,
        "gradient_accumulation_steps": training.gradient_accumulation_steps,
        "learning_rate": training.learning_rate,
        "num_train_epochs": training.num_train_epochs,
        "max_steps": training.max_steps,
        "weight_decay": training.weight_decay,
        "warmup_ratio": training.warmup_ratio,
        "max_grad_norm": training.max_grad_norm,
        "lr_scheduler_type": training.lr_scheduler_type,
        "optim": training.optim,
        "fp16": training.fp16,
        "bf16": training.bf16,
        "gradient_checkpointing": training.gradient_checkpointing,
        "logging_steps": training.logging_steps,
        "eval_steps": training.eval_steps,
        "save_steps": training.save_steps,
        "save_total_limit": training.save_total_limit,
        "save_strategy": "steps",
        "save_only_model": False,
        "logging_strategy": "steps",
        "dataloader_num_workers": training.dataloader_num_workers,
        "dataloader_pin_memory": True,
        "seed": training.seed,
        "data_seed": training.seed,
        "report_to": [],
        "remove_unused_columns": False,
        "label_names": ["labels"],
        "load_best_model_at_end": False,
        "save_safetensors": True,
        "use_cpu": False,
        "fp16_full_eval": False,
        "bf16_full_eval": False,
        "prediction_loss_only": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "ddp_find_unused_parameters": config.distributed.ddp_find_unused_parameters,
        "ddp_backend": config.distributed.backend,
        "ddp_timeout": 1800,
    }
    parameters = set(inspect.signature(TrainingArguments.__init__).parameters)
    required = {
        "output_dir",
        "per_device_train_batch_size",
        "per_device_eval_batch_size",
        "gradient_accumulation_steps",
        "learning_rate",
        "num_train_epochs",
        "max_steps",
        "fp16",
        "bf16",
        "gradient_checkpointing",
        "gradient_checkpointing_kwargs",
        "eval_steps",
        "save_steps",
        "save_strategy",
        "save_only_model",
        "seed",
        "data_seed",
        "remove_unused_columns",
        "label_names",
        "ddp_find_unused_parameters",
        "ddp_backend",
        "ddp_timeout",
    }
    missing = sorted(required - parameters)
    strategy_key = next(
        (key for key in ("eval_strategy", "evaluation_strategy") if key in parameters),
        None,
    )
    if missing:
        raise SFTError(
            "installed transformers.TrainingArguments does not expose required "
            f"PostRL settings: {missing}"
        )
    if strategy_key is None:
        raise SFTError(
            "installed transformers.TrainingArguments exposes neither "
            "eval_strategy nor evaluation_strategy"
        )

    effective_kwargs = {
        key: value for key, value in kwargs.items() if key in parameters
    }
    effective_kwargs[strategy_key] = "steps"
    return TrainingArguments(**effective_kwargs)


def batch_fingerprint(inputs: Mapping[str, Any]) -> dict[str, Any] | None:
    """Identify the first training batch each rank consumes.

    Accelerate shards the logical batch stream across ranks.  Recording the first
    batch fingerprint lets ``distributed.json`` show that the workers are not
    silently reusing the same examples.
    """
    tensor = inputs.get("input_ids")
    if tensor is None:
        return None
    values = tensor.detach().to("cpu").tolist()
    encoded = json.dumps(values, separators=(",", ":")).encode("utf-8")
    return {
        "sha256": hashlib.sha256(encoded).hexdigest(),
        "shape": list(tensor.shape),
    }


def inverse_frequency_class_weights(
    feasible_count: int,
    infeasible_count: int,
) -> dict[str, float]:
    """Return mean-one inverse-frequency weights for the two feasibility classes."""
    if feasible_count < 1 or infeasible_count < 1:
        raise SFTError(
            "SFT training requires at least one feasible and one infeasible example; "
            f"observed feasible={feasible_count}, infeasible={infeasible_count}"
        )
    total = feasible_count + infeasible_count
    return {
        "feasible": total / (2.0 * feasible_count),
        "infeasible": total / (2.0 * infeasible_count),
    }


def class_balanced_completion_loss(
    logits: Any,
    labels: Any,
    example_feasible: Any,
    *,
    feasible_weight: float,
    infeasible_weight: float,
) -> Any:
    """Average completion-token loss per example, then balance feasibility classes."""
    import torch
    from torch.nn import functional

    if not math.isfinite(feasible_weight) or feasible_weight <= 0.0:
        raise SFTError("feasible loss weight must be positive and finite")
    if not math.isfinite(infeasible_weight) or infeasible_weight <= 0.0:
        raise SFTError("infeasible loss weight must be positive and finite")
    if logits.ndim != 3 or labels.ndim != 2:
        raise SFTError("expected logits [batch, sequence, vocab] and labels [batch, sequence]")
    if logits.shape[:2] != labels.shape:
        raise SFTError("logit and label batch/sequence dimensions do not match")
    if example_feasible.numel() != labels.shape[0]:
        raise SFTError("one feasibility class is required per example")

    shifted_logits = logits[:, :-1, :].contiguous().float()
    shifted_labels = labels[:, 1:].contiguous()
    token_losses = functional.cross_entropy(
        shifted_logits.view(-1, shifted_logits.shape[-1]),
        shifted_labels.view(-1),
        ignore_index=-100,
        reduction="none",
    ).view(shifted_labels.shape)
    supervised = shifted_labels.ne(-100)
    token_counts = supervised.sum(dim=1)
    if bool((token_counts == 0).any()):
        raise SFTError("every training example must contain supervised completion tokens")
    per_example = (token_losses * supervised).sum(dim=1) / token_counts.clamp_min(1)

    flags = example_feasible.to(device=logits.device, dtype=torch.bool).view(-1)
    weights = torch.where(
        flags,
        torch.full_like(per_example, float(feasible_weight)),
        torch.full_like(per_example, float(infeasible_weight)),
    )
    # Divide by batch size, not by the sum of weights. With per-device batch=1,
    # normalising by sum(weights) would cancel the class weight entirely.
    return (per_example * weights).mean()


def _trainer_classes() -> tuple[Any, Any]:
    """Create Trainer subclasses without importing transformers at module import."""
    from transformers import Trainer, TrainerCallback

    class LossRecordingTrainer(Trainer):
        # This objective is a per-microbatch mean, not a loss already normalised
        # across accumulated microbatches. Qwen2.forward accepts **kwargs, so
        # Trainer 5.20.2 otherwise assumes num_items_in_batch has scaled the loss.
        loss_is_scaled_for_ga = False

        def __init__(
            self,
            *args: Any,
            feasible_loss_weight: float = 1.0,
            infeasible_loss_weight: float = 1.0,
            **kwargs: Any,
        ) -> None:
            super().__init__(*args, **kwargs)
            self.feasible_loss_weight = float(feasible_loss_weight)
            self.infeasible_loss_weight = float(infeasible_loss_weight)
            self.training_loss_history: list[float] = []
            self.evaluation_loss_history: list[float] = []
            self.distributed_audit: Any = None

        def training_step(self, model: Any, inputs: Any, *args: Any, **kwargs: Any) -> Any:
            audit = getattr(self, "distributed_audit", None)
            if audit is not None:
                audit.observe_batch(inputs)
            return super().training_step(model, inputs, *args, **kwargs)

        def compute_loss(
            self,
            model: Any,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Any | None = None,
            **kwargs: Any,
        ) -> Any:
            # The class-balanced objective averages per example, not over Trainer's
            # accumulated token count. Trainer is explicitly told to scale by GA.
            del num_items_in_batch
            labels = inputs.get("labels")
            example_feasible = inputs.get("example_feasible")
            if labels is None or example_feasible is None:
                raise SFTError(
                    "class-balanced SFT loss requires labels and example_feasible metadata"
                )
            model_inputs = {
                key: value
                for key, value in inputs.items()
                if key not in {"labels", "example_feasible"}
            }
            outputs = model(**model_inputs)
            loss = class_balanced_completion_loss(
                outputs.logits,
                labels,
                example_feasible,
                feasible_weight=self.feasible_loss_weight,
                infeasible_weight=self.infeasible_loss_weight,
            )
            value = float(loss.detach().float().item())
            history = (
                self.training_loss_history if model.training
                else self.evaluation_loss_history
            )
            history.append(value)
            return (loss, outputs) if return_outputs else loss

    class GradientAuditCallback(TrainerCallback):
        def __init__(self) -> None:
            self.norms: list[float] = []
            self._handles: list[Any] = []

        def register(self, model: Any) -> None:
            """Attach gradient hooks explicitly; do not rely on callback kwargs."""
            for _, parameter in model.named_parameters():
                if parameter.requires_grad:
                    self._handles.append(parameter.register_hook(self._record))

        def on_train_begin(
            self, args: Any, state: Any, control: Any, **kwargs: Any
        ) -> None:
            if self._handles:
                return
            model = kwargs.get("model")
            if model is not None:
                self.register(model)

        def _record(self, gradient: Any) -> Any:
            if gradient is not None:
                self.norms.append(float(gradient.detach().float().norm()))
            return gradient

        def on_train_end(
            self, args: Any, state: Any, control: Any, **kwargs: Any
        ) -> None:
            for handle in self._handles:
                handle.remove()
            self._handles.clear()

        def to_dict(self) -> dict[str, Any]:
            finite = [norm for norm in self.norms if math.isfinite(norm)]
            return {
                "hook_calls": len(self.norms),
                "finite_hook_calls": len(finite),
                "nonzero_hook_calls": sum(1 for norm in finite if norm > 0.0),
                "min": min(finite) if finite else None,
                "max": max(finite) if finite else None,
                "mean": (sum(finite) / len(finite)) if finite else None,
                "all_finite": len(finite) == len(self.norms),
            }

    return LossRecordingTrainer, GradientAuditCallback


def _resolve_torch_optimizer(optimizer: Any) -> Any:
    """Unwrap Accelerate optimizer wrappers to reach the real PyTorch optimizer.

    Accelerate's AcceleratedOptimizer delegates many attributes to its wrapped
    optimizer, but calling register_step_pre_hook through the wrapper binds the
    PyTorch Optimizer implementation to the wrapper itself.  The hook registry
    lives on the underlying torch.optim.Optimizer, so unwrap wrappers first.
    """
    original = optimizer
    seen: set[int] = set()

    while optimizer is not None and id(optimizer) not in seen:
        seen.add(id(optimizer))
        wrapped = getattr(optimizer, "optimizer", None)
        if wrapped is None or wrapped is optimizer:
            break
        optimizer = wrapped

    register_hook = getattr(optimizer, "register_step_pre_hook", None)
    if callable(register_hook):
        return optimizer

    received = "None" if original is None else type(original).__name__
    raise SFTError(
        "could not resolve the underlying torch.optim.Optimizer for the "
        f"distributed audit hook (received {received})"
    )


def _distributed_audit_callback() -> Any:
    """Build the rank-aware audit callback with a deferred torch import."""
    from transformers import TrainerCallback

    class DistributedAuditCallback(TrainerCallback):
        def __init__(
            self,
            context: DistributedContext,
            model: Any,
            *,
            checksum_interval: int,
        ) -> None:
            self.context = context
            self.model = model
            self.checksum_interval = max(1, checksum_interval)
            self.optimizer_steps = 0
            self.gradient_sync: list[dict[str, Any]] = []
            self.parameter_checksums: list[dict[str, Any]] = []
            self.first_batch: dict[str, Any] | None = None
            self._optimizer_hook: Any = None

        def observe_batch(self, inputs: Mapping[str, Any]) -> None:
            if self.first_batch is None:
                self.first_batch = batch_fingerprint(inputs)
                if hasattr(self, "rank_report"):
                    self.rank_report["first_batch"] = self.first_batch

        def _gpu_name(self) -> str:
            import torch

            if not torch.cuda.is_available():
                return "cpu"
            return torch.cuda.get_device_name(self.context.local_rank)

        def on_train_begin(
            self, args: Any, state: Any, control: Any, **kwargs: Any
        ) -> None:
            import torch

            optimizer = kwargs.get("optimizer")
            if optimizer is None:
                # CallbackHandler may expose the live optimizer either on the
                # callback or through the explicit trainer reference below.
                optimizer = getattr(self, "optimizer", None)
            if optimizer is None:
                trainer = getattr(self, "trainer", None)
                optimizer = getattr(trainer, "optimizer", None)
            optimizer = _resolve_torch_optimizer(optimizer)
            self._optimizer_hook = optimizer.register_step_pre_hook(
                self._on_optimizer_step
            )
            self.initial_parameters = parameter_checksum(self.model)
            self.initial_parameter_ranks = gather_checksums(self.initial_parameters)
            self.initial_parameters_match = checksums_match(self.initial_parameter_ranks)
            self.rank_report: dict[str, Any] = {
                "rank": self.context.global_rank,
                "local_rank": self.context.local_rank,
                "world_size": self.context.world_size,
                "gpu_name": self._gpu_name(),
                "device": str(next(self.model.parameters()).device),
                "parameter_count": sum(
                    parameter.numel() for parameter in self.model.parameters()
                ),
                "trainable_parameter_count": sum(
                    parameter.numel()
                    for parameter in self.model.parameters()
                    if parameter.requires_grad
                ),
                "initial_parameter_checksum": self.initial_parameters,
                "initial_parameter_checksums_match": self.initial_parameters_match,
                "optimizer_steps": 0,
                "first_batch": self.first_batch,
                "gradient_sync": self.gradient_sync,
                "parameter_checksums": self.parameter_checksums,
                "peak_allocated_bytes": None,
                "peak_reserved_bytes": None,
            }
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(self.context.local_rank)

        def _on_optimizer_step(self, optimizer: Any, args: Any, kwargs: Any) -> None:
            self.optimizer_steps += 1
            self.rank_report["optimizer_steps"] = self.optimizer_steps
            if (self.optimizer_steps - 1) % self.checksum_interval != 0:
                return
            checksum = gradient_checksum(self.model)
            ranks = gather_checksums(checksum)
            self.gradient_sync.append(
                {
                    "optimizer_step": self.optimizer_steps,
                    "global_step": int(getattr(self.trainer.state, "global_step", 0)),
                    "gradient": checksum,
                    "rank_checksums": ranks,
                    "synchronised": checksums_match(ranks),
                }
            )

        def on_step_end(
            self, args: Any, state: Any, control: Any, **kwargs: Any
        ) -> None:
            step = int(getattr(state, "global_step", 0))
            if step % self.checksum_interval != 0:
                return
            if self.parameter_checksums and self.parameter_checksums[-1]["global_step"] == step:
                return
            checksum = parameter_checksum(self.model)
            ranks = gather_checksums(checksum)
            self.parameter_checksums.append(
                {
                    "global_step": step,
                    "parameters": checksum,
                    "rank_checksums": ranks,
                    "synchronised": checksums_match(ranks),
                }
            )

        def on_train_end(
            self, args: Any, state: Any, control: Any, **kwargs: Any
        ) -> None:
            import torch

            if self._optimizer_hook is not None:
                self._optimizer_hook.remove()
                self._optimizer_hook = None
            final = parameter_checksum(self.model)
            ranks = gather_checksums(final)
            self.rank_report["final_parameter_checksum"] = final
            self.rank_report["final_parameter_checksums_match"] = checksums_match(ranks)
            final_step = int(getattr(state, "global_step", 0))
            _append_final_parameter_event(
                self.parameter_checksums,
                final,
                ranks,
                final_step,
            )
            if torch.cuda.is_available():
                self.rank_report["peak_allocated_bytes"] = int(
                    torch.cuda.max_memory_allocated(self.context.local_rank)
                )
                self.rank_report["peak_reserved_bytes"] = int(
                    torch.cuda.max_memory_reserved(self.context.local_rank)
                )
                self.rank_report["peak_allocated_gb"] = (
                    self.rank_report["peak_allocated_bytes"] / (1024**3)
                )
                self.rank_report["peak_reserved_gb"] = (
                    self.rank_report["peak_reserved_bytes"] / (1024**3)
                )

        def to_dict(self) -> dict[str, Any]:
            return dict(self.rank_report)

    return DistributedAuditCallback


def _checksum_interval(config: SFTExperimentConfig) -> int:
    if config.training.max_steps != -1 and config.training.max_steps <= 8:
        return 1
    return max(1, config.training.logging_steps)



def _append_final_parameter_event(
    parameter_checksums: list[dict[str, Any]],
    final_checksum: Mapping[str, Any],
    rank_checksums: list[Mapping[str, Any]],
    global_step: int,
) -> None:
    """Ensure the final optimizer step has a synchronised parameter snapshot."""
    if parameter_checksums and parameter_checksums[-1].get("global_step") == global_step:
        return
    parameter_checksums.append(
        {
            "global_step": global_step,
            "parameters": dict(final_checksum),
            "rank_checksums": [dict(item) for item in rank_checksums],
            "synchronised": checksums_match(rank_checksums),
            "final_step": True,
        }
    )


def _rank_zero_call(
    context: DistributedContext,
    label: str,
    operation: Callable[[], Any],
) -> Any:
    """Run shared work on rank zero and propagate Python exceptions to all ranks."""
    result = None
    error = None
    if context.is_main_process:
        try:
            result = operation()
        except Exception as exc:  # noqa: BLE001 - rank-zero failures must reach every rank.
            error = f"{type(exc).__name__}: {exc}"

    outcomes = (
        gather_checksums({"error": error, "result": result})
        if context.is_distributed
        else [{"error": error, "result": result}]
    )
    primary = outcomes[0]
    if primary.get("error") is not None:
        raise SFTError(f"{label} failed on rank zero: {primary['error']}")
    return primary.get("result")


def _training_acceptance_report(
    config: SFTExperimentConfig,
    context: DistributedContext,
    distributed_report: Mapping[str, Any],
    model_bundle: Mapping[str, Any],
    lora_report: Mapping[str, Any],
    training_losses: list[float],
    gradient_audit: Mapping[str, Any],
    parameter_delta: Mapping[str, Any],
    adapter_files: Mapping[str, Any],
    reload_report: Mapping[str, Any],
    actual_optimizer_steps: int,
    expected_optimizer_steps: int,
) -> dict[str, Any]:
    """Evaluate hard gates before a training run can be marked complete."""
    checks: dict[str, dict[str, Any]] = {}
    failures: list[str] = []

    def record(name: str, passed: bool, detail: str) -> None:
        checks[name] = {"passed": bool(passed), "detail": detail}
        if not passed:
            failures.append(name)

    rank_reports = list(distributed_report.get("rank_reports", []))
    expected_world_size = context.world_size
    record(
        "rank_count",
        len(rank_reports) == expected_world_size,
        f"expected {expected_world_size}, observed {len(rank_reports)}",
    )
    record(
        "effective_global_batch",
        distributed_report.get("effective_global_batch_size")
        == config.distributed.effective_batch_size,
        (
            f"expected {config.distributed.effective_batch_size}, observed "
            f"{distributed_report.get('effective_global_batch_size')}"
        ),
    )
    record(
        "training_schedule_completed",
        expected_optimizer_steps > 0
        and actual_optimizer_steps == expected_optimizer_steps,
        (
            f"expected Trainer optimizer steps={expected_optimizer_steps}, "
            f"observed={actual_optimizer_steps}"
        ),
    )

    initial_checksums = distributed_report.get("initial_parameter_checksums", [])
    record(
        "initial_parameter_replication",
        len(initial_checksums) == expected_world_size
        and checksums_match(initial_checksums),
        f"matching initial parameter replicas: {checksums_match(initial_checksums)}",
    )
    final_checksums = distributed_report.get("final_parameter_checksums", [])
    record(
        "final_parameter_replication",
        bool(distributed_report.get("final_parameter_checksums_complete"))
        and bool(distributed_report.get("final_parameter_checksums_match"))
        and len(final_checksums) == expected_world_size
        and checksums_match(final_checksums),
        f"matching final parameter replicas: {checksums_match(final_checksums)}",
    )

    record(
        "distinct_rank_batches",
        not context.is_distributed
        or bool(distributed_report.get("rank_first_batches_distinct")),
        f"distinct first batches: {distributed_report.get('rank_first_batches_distinct')}",
    )

    # Smoke mode needs two explicit optimizer updates. Full mode may resume
    # with only one update left; its exact global schedule is checked separately.
    required_steps = (
        max(2, config.training.max_steps)
        if 0 < config.training.max_steps <= 8
        else 1
    )
    replica_parameter_counts: list[int] = []
    for rank_index, report in enumerate(rank_reports):
        rank = report.get("rank")
        record(
            f"rank_{rank_index}_identity",
            rank == rank_index
            and report.get("local_rank") == rank_index
            and report.get("world_size") == expected_world_size,
            (
                f"rank={rank}, local_rank={report.get('local_rank')}, "
                f"world_size={report.get('world_size')}"
            ),
        )
        expected_device = f"cuda:{rank_index}"
        record(
            f"rank_{rank_index}_device",
            report.get("device") == expected_device,
            f"expected full replica on {expected_device}, observed {report.get('device')}",
        )
        gpu_name = str(report.get("gpu_name", ""))
        record(
            f"rank_{rank_index}_gpu",
            not config.experiment.require_t4 or "t4" in gpu_name.lower(),
            f"GPU: {gpu_name or 'missing'}",
        )
        parameter_count = int(report.get("parameter_count") or 0)
        trainable_count = int(report.get("trainable_parameter_count") or 0)
        replica_parameter_counts.append(parameter_count)
        record(
            f"rank_{rank_index}_full_model_parameter_count",
            parameter_count > trainable_count > 0,
            f"total parameters={parameter_count}, trainable parameters={trainable_count}",
        )
        record(
            f"rank_{rank_index}_optimizer_steps",
            int(report.get("optimizer_steps") or 0) >= required_steps,
            (
                f"required at least {required_steps} optimizer updates, observed "
                f"{report.get('optimizer_steps')}"
            ),
        )
        record(
            f"rank_{rank_index}_first_batch",
            isinstance(report.get("first_batch"), Mapping)
            and bool(report["first_batch"].get("sha256")),
            "first training batch fingerprint is present",
        )

        gradient_events = list(report.get("gradient_sync", []))
        required_gradient_events = 2 if _checksum_interval(config) == 1 else 1
        gradient_events_valid = len(gradient_events) >= required_gradient_events
        gradient_details: list[str] = []
        for event in gradient_events:
            gradient = event.get("gradient", {})
            valid = (
                bool(event.get("synchronised"))
                and int(gradient.get("expected_tensor_count") or 0) > 0
                and int(gradient.get("missing_tensor_count") or 0) == 0
                and int(gradient.get("non_finite_tensor_count") or 0) == 0
                and int(gradient.get("tensor_count") or 0)
                == int(gradient.get("expected_tensor_count") or -1)
                and int(gradient.get("nonzero_tensor_count") or 0) > 0
                and math.isfinite(float(gradient.get("l2_norm") or 0.0))
                and float(gradient.get("l2_norm") or 0.0) > 0.0
                and len(event.get("rank_checksums", [])) == expected_world_size
            )
            gradient_events_valid = gradient_events_valid and valid
            gradient_details.append(
                f"step={event.get('optimizer_step')}: "
                f"sync={event.get('synchronised')}, "
                f"expected={gradient.get('expected_tensor_count')}, "
                f"observed={gradient.get('tensor_count')}, "
                f"missing={gradient.get('missing_tensor_count')}, "
                f"nonfinite={gradient.get('non_finite_tensor_count')}"
            )
        record(
            f"rank_{rank_index}_synchronised_gradients",
            gradient_events_valid,
            (
                f"required at least {required_gradient_events} audit events; "
                + ("; ".join(gradient_details) or "no post-accumulation gradient snapshots")
            ),
        )

        parameter_events = list(report.get("parameter_checksums", []))
        parameter_events_valid = bool(parameter_events) and all(
            bool(event.get("synchronised"))
            and isinstance(event.get("parameters"), Mapping)
            and bool(event["parameters"].get("sha256"))
            for event in parameter_events
        )
        record(
            f"rank_{rank_index}_parameter_updates",
            parameter_events_valid,
            f"parameter checksum events: {len(parameter_events)}",
        )

        vram_valid = (
            int(report.get("peak_allocated_bytes") or 0) > 0
            and int(report.get("peak_reserved_bytes") or 0) > 0
        )
        record(
            f"rank_{rank_index}_vram_metadata",
            vram_valid,
            (
                f"peak allocated={report.get('peak_allocated_bytes')}, "
                f"reserved={report.get('peak_reserved_bytes')}"
            ),
        )

    record(
        "matching_replica_parameter_counts",
        len(replica_parameter_counts) == expected_world_size
        and len(set(replica_parameter_counts)) == 1,
        f"parameter counts per rank: {replica_parameter_counts}",
    )

    local_rank = context.local_rank
    expected_device_map = f"cuda:{local_rank}"
    record(
        "full_model_replica_placement",
        model_bundle.get("device_map") == expected_device_map
        and model_bundle.get("loaded_device") == expected_device_map,
        (
            f"expected device_map/loaded_device={expected_device_map}, observed "
            f"{model_bundle.get('device_map')}/{model_bundle.get('loaded_device')}"
        ),
    )
    record(
        "lora_trainable_parameters",
        int(lora_report.get("trainable_parameters") or 0) > 0
        and int(lora_report.get("trainable_tensor_count") or 0) > 0,
        (
            f"trainable parameters={lora_report.get('trainable_parameters')}, "
            f"tensors={lora_report.get('trainable_tensor_count')}"
        ),
    )
    record(
        "gradient_hook_audit",
        bool(gradient_audit.get("all_finite"))
        and int(gradient_audit.get("nonzero_hook_calls") or 0) > 0,
        (
            f"finite={gradient_audit.get('all_finite')}, "
            f"nonzero hook calls={gradient_audit.get('nonzero_hook_calls')}"
        ),
    )
    record(
        "training_loss_history",
        bool(training_losses) and all(math.isfinite(float(value)) for value in training_losses),
        f"finite training loss entries: {len(training_losses)}",
    )
    record(
        "parameter_delta",
        float(parameter_delta.get("l2_norm") or 0.0) > 0.0
        and int(parameter_delta.get("changed_parameters") or 0) > 0,
        (
            f"L2 delta={parameter_delta.get('l2_norm')}, "
            f"changed parameters={parameter_delta.get('changed_parameters')}"
        ),
    )
    record(
        "adapter_artifacts",
        bool(adapter_files.get("config"))
        and bool(adapter_files.get("weights"))
        and int(adapter_files.get("weight_bytes") or 0) > 0,
        (
            f"config={bool(adapter_files.get('config'))}, "
            f"weight files={len(adapter_files.get('weights', []))}, "
            f"weight bytes={adapter_files.get('weight_bytes')}"
        ),
    )
    reload_detail = (
        "strict reload disabled"
        if not config.training.strict_reload_check
        else (
            f"matches in-memory={reload_report.get('matches_in_memory_adapter')}, "
            f"deterministic={reload_report.get('deterministic_reload')}"
        )
    )
    record(
        "adapter_reload",
        (
            not config.training.strict_reload_check
            or (
                bool(reload_report.get("matches_in_memory_adapter"))
                and bool(reload_report.get("deterministic_reload"))
            )
        ),
        reload_detail,
    )

    return {
        "passed": not failures,
        "checks": checks,
        "failures": failures,
    }



def _prepare_distributed_context(
    config: SFTExperimentConfig,
) -> tuple[DistributedContext, Any]:
    """Validate the launcher and initialise process state through Accelerate."""
    context = DistributedContext.from_env()
    if config.distributed.enabled:
        if context.world_size != config.distributed.world_size:
            raise SFTError(
                f"dual-T4 configuration requires WORLD_SIZE="
                f"{config.distributed.world_size}, found {context.world_size}; "
                "launch with: torchrun --standalone --nnodes=1 "
                f"--nproc-per-node={config.distributed.world_size} "
                "scripts/gridrl/train_sft.py ..."
            )
        hardware = distributed_preflight(
            require_world_size=config.distributed.world_size,
            require_t4=config.experiment.require_t4,
            backend=config.distributed.backend,
            require_torchrun=context.is_distributed,
        )
        initialize_distributed(context, backend=config.distributed.backend)
        return context, hardware

    if context.is_distributed:
        raise SFTError(
            "this configuration is single-GPU but the process was launched with "
            "torchrun; use configs/gridrl/sft_dual_t4.yaml for DDP"
        )
    hardware = preflight(require_t4=config.experiment.require_t4)
    initialize_distributed(context)
    return context, hardware


def run_sft(
    config_path: str | Path,
    *,
    mode: str | None = None,
    project_root: str | Path | None = None,
    dataset_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    resume_from_checkpoint: str | bool | None = None,
    overwrite: bool = False,
    regenerate_dataset: bool = False,
) -> dict[str, Any]:
    """Run the full Phase 3 SFT pipeline and write auditable artefacts.

    The function refuses to run without CUDA and, under the dual-T4 config,
    without exactly two T4s and a two-process torchrun environment.  Only rank
    zero writes shared artefacts; every rank participates in training.
    """
    config = load_sft_config(config_path, mode=mode)
    root = resolve_project_root(config_path, project_root)
    source_fingerprint = compute_source_fingerprint(root)
    dataset_config_path, dataset_path, configured_output = resolve_training_paths(
        config,
        root,
        dataset_dir=dataset_dir,
        output_dir=output_dir,
    )
    output = Path(configured_output)
    marker = output / "run_complete.json"
    if marker.exists() and not overwrite:
        raise SFTError(
            f"training artefacts already exist in {output}; pass overwrite=True "
            "to rerun or use a fresh mode/output directory"
        )

    # Resolve resumption before loading models so an explicit/auto checkpoint is
    # validated on every rank and interrupted-run metadata may be rewritten.
    resume_value = (
        resume_from_checkpoint
        if resume_from_checkpoint is not None
        else config.training.resume_from_checkpoint
    )
    resume_requested = resume_value is True or (
        isinstance(resume_value, str) and resume_value.strip().lower() == "auto"
    )
    resume = resolve_resume_checkpoint(
        resume_value,
        output / "checkpoints",
        expected_world_size=(
            config.distributed.world_size if config.distributed.enabled else 1
        ),
        require_scaler=config.training.fp16,
    )
    if resume_requested and resume is None:
        raise SFTError(
            "automatic resume was requested, but no checkpoint contains complete "
            "adapter, optimizer, scheduler, Trainer and per-rank RNG state. "
            "Use a fresh output directory or RESET_OUTPUTS=True for a new run."
        )
    if resume is not None and overwrite:
        raise SFTError(
            "overwrite and checkpoint resume are mutually exclusive; resume preserves "
            "the original run, while overwrite starts a fresh run"
        )
    allow_rewrite = overwrite or resume is not None

    _require_training_stack()
    try:
        context, hardware = _prepare_distributed_context(config)
    except BaseException:
        with suppress(Exception):
            destroy_process_group()
        raise

    try:
        seed_everything(config.training.seed)
        environment = collect_environment()
        effective_batch = effective_global_batch_size(
            config.training.per_device_train_batch_size,
            config.training.gradient_accumulation_steps,
            context.world_size,
        )
        if effective_batch != config.distributed.effective_batch_size:
            raise SFTError(
                f"effective global batch size {effective_batch} does not match "
                f"distributed.effective_batch_size={config.distributed.effective_batch_size}"
            )

        if overwrite:
            _rank_zero_call(
                context,
                "clear stale training state for fresh overwrite",
                lambda: _clear_fresh_training_state(output),
            )

        def write_startup_metadata() -> None:
            output.mkdir(parents=True, exist_ok=True)
            if overwrite and marker.exists():
                marker.unlink()
            _write_json(output / "config.json", config.to_dict(), overwrite=allow_rewrite)
            _write_json(
                output / "environment.json", environment, overwrite=allow_rewrite
            )
            _write_json(
                output / "hardware.json", hardware.to_dict(), overwrite=allow_rewrite
            )
            _write_json(
                output / "source_fingerprint.json",
                source_fingerprint,
                overwrite=allow_rewrite,
            )

        def audit_dataset() -> dict[str, Any]:
            report = ensure_dataset(
                dataset_config_path, dataset_path, regenerate=regenerate_dataset
            )
            if resume is not None:
                _validate_resume_provenance(
                    output,
                    resume,
                    config,
                    report["manifest"],
                    source_fingerprint,
                    environment,
                )
            _write_json(
                output / "dataset_audit.json", report, overwrite=allow_rewrite
            )
            return report

        dataset_report = _rank_zero_call(context, "generate and audit dataset", audit_dataset)
        _rank_zero_call(context, "write startup metadata", write_startup_metadata)

    except BaseException:
        with suppress(Exception):
            destroy_process_group()
        raise

    vram: dict[str, Any] = {}
    model = None
    trainer = None
    try:
        with measure_vram("tokenizer_load") as stage:
            tokenizer = load_tokenizer(config.model)
        vram["tokenizer_load"] = stage

        with measure_vram("base_model_load") as stage:
            bundle = load_base_model(
                config.model,
                config.quantization,
                device_map=device_map_for_context(context),
                expected_device_index=context.local_rank,
            )
        model = bundle.model
        vram["base_model_load"] = stage

        with measure_vram("lora_injection") as stage:
            model, lora_report = inject_lora(
                model,
                config.lora,
                gradient_checkpointing=config.training.gradient_checkpointing,
            )
        vram["lora_injection"] = stage

        train_records = load_split_records(dataset_path, config.data.train_split)
        validation_records = load_split_records(
            dataset_path, config.data.validation_split
        )
        train_build = prepare_sft_examples(
            train_records,
            tokenizer,
            config.data,
            expected_split=config.data.train_split,
        )
        validation_build = prepare_sft_examples(
            validation_records,
            tokenizer,
            config.data,
            expected_split=config.data.validation_split,
        )
        _rank_zero_call(
            context,
            "write tokenized data statistics",
            lambda: _write_json(
                output / "data_stats.json",
                {"train": train_build.to_dict(), "validation": validation_build.to_dict()},
                overwrite=allow_rewrite,
            ),
        )

        collator = SFTDataCollator(tokenizer, pad_to_multiple_of=8)
        train_dataset = TokenizedSFTDataset(train_build.examples)
        validation_dataset = TokenizedSFTDataset(validation_build.examples)
        loss_class_weights = inverse_frequency_class_weights(
            train_build.stats.feasible_count,
            train_build.stats.infeasible_count,
        )

        probe: dict[str, Any] | None = None
        if config.training.probe_forward_backward:
            probe_batch = collator([train_build.examples[0].to_dataset_row()])
            probe_batch.pop("example_feasible")
            with measure_vram("forward_backward_probe") as stage:
                probe = run_forward_backward_probe(model, probe_batch)
            vram["forward_backward_probe"] = stage
        probe_ranks = gather_checksums(probe or {})

        snapshot = snapshot_trainable(model)
        initial_parameters = parameter_checksum(model)
        initial_parameter_ranks = gather_checksums(initial_parameters)

        LossRecordingTrainer, GradientAuditCallback = _trainer_classes()
        DistributedAuditCallback = _distributed_audit_callback()
        arguments = build_training_arguments(config, output)
        gradient_audit = GradientAuditCallback()
        gradient_audit.register(model)
        distributed_audit = DistributedAuditCallback(
            context,
            model,
            checksum_interval=_checksum_interval(config),
        )
        trainer = LossRecordingTrainer(
            model=model,
            args=arguments,
            train_dataset=train_dataset,
            eval_dataset=validation_dataset,
            data_collator=collator,
            callbacks=[gradient_audit, distributed_audit],
            feasible_loss_weight=loss_class_weights["feasible"],
            infeasible_loss_weight=loss_class_weights["infeasible"],
        )
        # Give the audit callback a direct reference so the optimizer hook is
        # attached even when CallbackHandler does not forward it as a kwarg.
        distributed_audit.trainer = trainer
        trainer.distributed_audit = distributed_audit
        started = time.perf_counter()
        with measure_vram("training") as stage:
            train_output = trainer.train(
                resume_from_checkpoint=None if resume is None else str(resume)
            )
        vram["training"] = stage
        training_seconds = time.perf_counter() - started
        actual_optimizer_steps = int(trainer.state.global_step)
        expected_optimizer_steps = int(trainer.state.max_steps)

        with measure_vram("validation_loss") as stage:
            validation_metrics = trainer.evaluate()
        vram["validation_loss"] = stage

        delta = parameter_delta_norm(model, snapshot)
        prompt_example = validation_build.examples[0]
        prompt_ids = prompt_example.input_ids[: prompt_example.prompt_tokens]
        expected_ids = generate_greedy_ids(model, tokenizer, prompt_ids, max_new_tokens=32)

        adapter_dir = output / "adapter"
        adapter_metadata = {
            "experiment": config.experiment.to_dict(),
            "model": bundle.to_dict(),
            "lora": lora_report.to_dict(),
            "training": config.training.to_dict(),
            "loss_class_weights": loss_class_weights,
            "distributed": config.distributed.to_dict(),
            "hardware": hardware.to_dict(),
            "parameter_delta": delta,
            "source_fingerprint": source_fingerprint,
            "runtime_fingerprint": runtime_fingerprint(environment),
        }
        def save_and_reload_adapter() -> dict[str, Any]:
            with measure_vram("adapter_save") as stage:
                saved_files = save_adapter(
                    model, tokenizer, adapter_dir, adapter_metadata
                )
            vram["adapter_save"] = stage
            reload = reload_adapter_check(
                model,
                tokenizer,
                adapter_dir,
                prompt_ids,
                expected_ids,
                max_new_tokens=32,
            )
            return {"adapter_files": saved_files, "reload_report": reload}

        adapter_result = _rank_zero_call(
            context, "save and reload adapter", save_and_reload_adapter
        )
        adapter_files = adapter_result["adapter_files"]
        reload_report = adapter_result["reload_report"]

        rank_reports = gather_checksums(distributed_audit.to_dict())
        final_parameter_checksums = [
            report.get("final_parameter_checksum") for report in rank_reports
        ]
        final_checksums_complete = (
            len(final_parameter_checksums) == context.world_size
            and all(checksum is not None for checksum in final_parameter_checksums)
        )
        first_batches = [report.get("first_batch") for report in rank_reports]
        first_batch_hashes = {
            batch["sha256"] for batch in first_batches if batch is not None
        }
        first_batches_distinct = (
            len(first_batches) == context.world_size
            and all(batch is not None for batch in first_batches)
            and (
                context.world_size == 1
                or (
                    len(first_batch_hashes) == len(first_batches)
                    and len(first_batches) > 1
                )
            )
        )
        distributed_report = {
            "context": context.to_dict(),
            "hardware": hardware.to_dict(),
            "effective_global_batch_size": effective_batch,
            "per_device_train_batch_size": config.training.per_device_train_batch_size,
            "gradient_accumulation_steps": config.training.gradient_accumulation_steps,
            "world_size": context.world_size,
            "initial_parameter_checksums": initial_parameter_ranks,
            "final_parameter_checksums": final_parameter_checksums,
            "final_parameter_checksums_complete": final_checksums_complete,
            "final_parameter_checksums_match": final_checksums_complete
            and checksums_match(final_parameter_checksums),
            "probe_rank_reports": probe_ranks,
            "rank_first_batches": first_batches,
            "rank_first_batches_distinct": first_batches_distinct,
            "rank_reports": rank_reports,
        }

        acceptance = _training_acceptance_report(
            config,
            context,
            distributed_report,
            bundle.to_dict(),
            lora_report.to_dict(),
            trainer.training_loss_history,
            gradient_audit.to_dict(),
            delta,
            adapter_files,
            reload_report,
            actual_optimizer_steps,
            expected_optimizer_steps,
        )
        if not acceptance["passed"]:
            failure_payload = {
                "status": "failed",
                "acceptance": acceptance,
                "distributed": distributed_report,
                "training": {
                    "gradient_audit": gradient_audit.to_dict(),
                    "parameter_delta": delta,
                },
            }
            _rank_zero_call(
                context,
                "write failed training audit",
                lambda: _write_json(
                    output / "run_failed.json",
                    failure_payload,
                    overwrite=True,
                ),
            )
            raise SFTError(
                "training acceptance gates failed: "
                + ", ".join(acceptance["failures"])
            )

        result: dict[str, Any] = {
            "status": "complete",
            "acceptance": acceptance,
            "mode": config.experiment.mode,
            "model": bundle.to_dict(),
            "hardware": hardware.to_dict(),
            "environment": environment,
            "source_fingerprint": source_fingerprint,
            "dataset": {
                "config": str(dataset_config_path),
                "dir": str(dataset_path),
                **dataset_report,
            },
            "data": {
                "train": train_build.stats.to_dict(),
                "validation": validation_build.stats.to_dict(),
            },
            "lora": lora_report.to_dict(),
            "distributed": distributed_report,
            "probe": probe,
            "training": {
                "seconds": training_seconds,
                "metrics": dict(train_output.metrics),
                "optimizer_steps": actual_optimizer_steps,
                "expected_optimizer_steps": expected_optimizer_steps,
                "source_fingerprint": source_fingerprint,
                "log_history": list(trainer.state.log_history),
                "losses": trainer.training_loss_history,
                "evaluation_losses": trainer.evaluation_loss_history,
                "gradient_audit": gradient_audit.to_dict(),
                "validation_metrics": dict(validation_metrics),
                "parameter_delta": delta,
                "loss_objective": "class_balanced_per_example_completion_ce",
                "loss_class_weights": loss_class_weights,
            },
            "adapter": {
                "dir": str(adapter_dir),
                "files": adapter_files,
                "reload_check": reload_report,
            },
            "vram": vram,
            "config": config.to_dict(),
        }
        def write_completed_run() -> None:
            for name, payload in (
                ("distributed.json", distributed_report),
                ("lora_report.json", lora_report.to_dict()),
                ("probe.json", probe),
                ("gradient_audit.json", gradient_audit.to_dict()),
                ("parameter_delta.json", delta),
                ("adapter_files.json", adapter_files),
                ("adapter_reload.json", reload_report),
                ("vram.json", vram),
            ):
                _write_json(output / name, payload, overwrite=allow_rewrite)
            _write_json(output / "run_complete.json", result, overwrite=allow_rewrite)

        _rank_zero_call(context, "write completed training artefacts", write_completed_run)
        return result
    finally:
        if trainer is not None:
            del trainer
        if model is not None:
            with suppress(Exception):  # pragma: no cover - best-effort cleanup
                release_model(model)
        with suppress(Exception):  # pragma: no cover - best-effort teardown
            destroy_process_group()
