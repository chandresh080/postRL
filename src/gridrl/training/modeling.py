"""Model loading, QLoRA injection, memory measurement and adapter verification.

All heavy imports (torch, transformers, peft, bitsandbytes) are deliberately local so
the Phase 3 CPU test suite can import this module without the GPU stack installed.
"""

from __future__ import annotations

import gc
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

from .config import LoraSpec, ModelSpec, QuantizationSpec


class DependencyError(RuntimeError):
    """Raised when the optional GPU training stack is unavailable."""


class HardwareError(RuntimeError):
    """Raised when the runtime does not match the single-T4 target."""


class TrainingError(RuntimeError):
    """Raised when training or adapter verification fails."""


def _safe_version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def collect_environment() -> dict[str, Any]:
    """Best-effort environment report; safe to call with or without torch."""
    environment: dict[str, Any] = {
        "python": sys.version,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            name: _safe_version(name)
            for name in (
                "torch",
                "transformers",
                "peft",
                "bitsandbytes",
                "accelerate",
                "huggingface-hub",
                "safetensors",
                "tokenizers",
                "scipy",
                "numpy",
                "pyyaml",
            )
        },
    }
    try:
        import torch

        environment["torch"] = torch.__version__
        environment["cuda_available"] = bool(torch.cuda.is_available())
        environment["cuda_version"] = torch.version.cuda
        environment["cudnn_version"] = torch.backends.cudnn.version()
        environment["gpu_count"] = torch.cuda.device_count() if torch.cuda.is_available() else 0
    except ImportError:
        environment["torch"] = None
        environment["cuda_available"] = False
        environment["cuda_version"] = None
        environment["cudnn_version"] = None
        environment["gpu_count"] = 0
    return environment


@dataclass(frozen=True)
class GPUInfo:
    name: str
    count: int
    total_memory_bytes: int
    free_memory_bytes: int
    cuda_version: str | None
    torch_version: str
    is_t4: bool
    compute_capability: tuple[int, int]
    multi_processor_count: int

    @property
    def total_memory_gb(self) -> float:
        return self.total_memory_bytes / (1024**3)

    @property
    def free_memory_gb(self) -> float:
        return self.free_memory_bytes / (1024**3)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "count": self.count,
            "total_memory_bytes": self.total_memory_bytes,
            "total_memory_gb": self.total_memory_gb,
            "free_memory_bytes": self.free_memory_bytes,
            "free_memory_gb": self.free_memory_gb,
            "cuda_version": self.cuda_version,
            "torch_version": self.torch_version,
            "is_t4": self.is_t4,
            "compute_capability": list(self.compute_capability),
            "multi_processor_count": self.multi_processor_count,
        }


def _require_torch() -> Any:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - GPU-only path
        raise DependencyError(
            "PyTorch is required for Phase 3 training/evaluation. "
            "On Kaggle use the preinstalled CUDA-enabled build."
        ) from exc
    return torch


def preflight(
    *,
    require_t4: bool = True,
    require_single_gpu: bool = True,
    minimum_vram_gb: float = 14.0,
    gpu_index: int = 0,
) -> GPUInfo:
    """Verify CUDA and the selected GPU's hardware properties."""
    torch = _require_torch()
    if not torch.cuda.is_available():
        raise HardwareError(
            "CUDA is not available; Phase 3 refuses to fall back to CPU training"
        )
    count = torch.cuda.device_count()
    if require_single_gpu and count != 1:
        raise HardwareError(f"expected exactly one GPU, found {count}")
    if gpu_index < 0 or gpu_index >= count:
        raise HardwareError(
            f"gpu_index {gpu_index} is outside the {count} visible GPU(s)"
        )

    properties = torch.cuda.get_device_properties(gpu_index)
    name = properties.name
    is_t4 = "t4" in name.lower()
    free_bytes, total_bytes = torch.cuda.mem_get_info(gpu_index)
    info = GPUInfo(
        name=name,
        count=count,
        total_memory_bytes=int(total_bytes),
        free_memory_bytes=int(free_bytes),
        cuda_version=torch.version.cuda,
        torch_version=torch.__version__,
        is_t4=is_t4,
        compute_capability=(properties.major, properties.minor),
        multi_processor_count=properties.multi_processor_count,
    )
    if require_t4 and not is_t4:
        raise HardwareError(
            f"expected a Tesla T4 at cuda:{gpu_index}, found {name!r}; "
            "do not describe this run as T4 validation"
        )
    if info.total_memory_gb < minimum_vram_gb:
        raise HardwareError(
            f"GPU {gpu_index} has {info.total_memory_gb:.1f} GiB, below the "
            f"{minimum_vram_gb:.1f} GiB T4 target"
        )
    return info


# --- Distributed runtime ---
# torchrun exports these variables; defaulting to a single process keeps the
# single-GPU fallback and CPU tests usable without distributed environment state.


@dataclass(frozen=True)
class DistributedContext:
    local_rank: int = 0
    global_rank: int = 0
    world_size: int = 1
    local_world_size: int = 1

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> DistributedContext:
        env = os.environ if environ is None else environ

        def read(name: str, default: int) -> int:
            raw = env.get(name)
            if raw is None or not str(raw).strip():
                return default
            try:
                return int(raw)
            except ValueError as exc:
                raise HardwareError(f"{name} must be an integer, got {raw!r}") from exc

        world_size = read("WORLD_SIZE", 1)
        local_world_size = read("LOCAL_WORLD_SIZE", world_size)
        global_rank = read("RANK", 0)
        local_rank = read("LOCAL_RANK", 0)
        if world_size < 1 or local_world_size < 1:
            raise HardwareError("WORLD_SIZE and LOCAL_WORLD_SIZE must be positive")
        if not 0 <= global_rank < world_size:
            raise HardwareError(f"RANK {global_rank} is outside world size {world_size}")
        if not 0 <= local_rank < local_world_size:
            raise HardwareError(
                f"LOCAL_RANK {local_rank} is outside local world size {local_world_size}"
            )
        return cls(
            local_rank=local_rank,
            global_rank=global_rank,
            world_size=world_size,
            local_world_size=local_world_size,
        )

    @property
    def is_distributed(self) -> bool:
        return self.world_size > 1

    @property
    def is_main_process(self) -> bool:
        return self.global_rank == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "local_rank": self.local_rank,
            "global_rank": self.global_rank,
            "world_size": self.world_size,
            "local_world_size": self.local_world_size,
            "is_distributed": self.is_distributed,
            "is_main_process": self.is_main_process,
        }


@dataclass(frozen=True)
class GPUStatus:
    index: int
    name: str
    total_memory_bytes: int
    free_memory_bytes: int
    is_t4: bool
    compute_capability: tuple[int, int]
    multi_processor_count: int

    @property
    def total_memory_gb(self) -> float:
        return self.total_memory_bytes / (1024**3)

    @property
    def free_memory_gb(self) -> float:
        return self.free_memory_bytes / (1024**3)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "name": self.name,
            "total_memory_bytes": self.total_memory_bytes,
            "total_memory_gb": self.total_memory_gb,
            "free_memory_bytes": self.free_memory_bytes,
            "free_memory_gb": self.free_memory_gb,
            "is_t4": self.is_t4,
            "compute_capability": list(self.compute_capability),
            "multi_processor_count": self.multi_processor_count,
        }


@dataclass(frozen=True)
class DistributedHardwareInfo:
    gpus: tuple[GPUStatus, ...]
    context: DistributedContext
    nccl_available: bool
    cuda_version: str | None
    torch_version: str
    backend: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "gpus": [gpu.to_dict() for gpu in self.gpus],
            "context": self.context.to_dict(),
            "nccl_available": self.nccl_available,
            "cuda_version": self.cuda_version,
            "torch_version": self.torch_version,
            "backend": self.backend,
        }

    def summary(self) -> str:
        names = ", ".join(gpu.name for gpu in self.gpus)
        memory = ", ".join(f"cuda:{gpu.index}={gpu.total_memory_gb:.1f} GiB" for gpu in self.gpus)
        return (
            f"Hardware: {len(self.gpus)} x {names} | {memory} | "
            f"NCCL={self.nccl_available} | backend={self.backend} | "
            f"world_size={self.context.world_size} | "
            f"rank={self.context.global_rank} | local_rank={self.context.local_rank}"
        )


def device_map_for_context(context: DistributedContext) -> str:
    """Every DDP worker keeps a complete model replica on its assigned GPU."""
    return f"cuda:{context.local_rank}"


def distributed_preflight(
    *,
    require_world_size: int = 2,
    require_t4: bool = True,
    minimum_vram_gb: float = 14.0,
    backend: str = "nccl",
    require_torchrun: bool = False,
    environ: Mapping[str, str] | None = None,
) -> DistributedHardwareInfo:
    """Validate the dual-T4 distributed target before any model is loaded."""
    torch = _require_torch()
    context = DistributedContext.from_env(environ)
    if not torch.cuda.is_available():
        raise HardwareError(
            "CUDA is not available; distributed Phase 3 refuses to fall back to CPU"
        )
    count = torch.cuda.device_count()
    if count != require_world_size:
        raise HardwareError(
            f"expected exactly {require_world_size} visible GPUs, found {count}"
        )
    if not torch.distributed.is_available():
        raise HardwareError("torch.distributed is unavailable in this PyTorch build")
    nccl_available = bool(torch.distributed.is_nccl_available())
    if backend == "nccl" and not nccl_available:
        raise HardwareError("NCCL is unavailable; dual-T4 DDP requires NCCL")
    if require_torchrun:
        if context.world_size != require_world_size:
            raise HardwareError(
                f"expected WORLD_SIZE={require_world_size}, found {context.world_size}; "
                "launch with torchrun --nproc-per-node=2"
            )
        if context.local_world_size != require_world_size:
            raise HardwareError(
                f"expected LOCAL_WORLD_SIZE={require_world_size}, "
                f"found {context.local_world_size}"
            )
        if context.local_rank >= count:
            raise HardwareError(
                f"LOCAL_RANK {context.local_rank} does not identify a visible GPU"
            )

    gpus: list[GPUStatus] = []
    for index in range(count):
        properties = torch.cuda.get_device_properties(index)
        free_bytes, total_bytes = torch.cuda.mem_get_info(index)
        is_t4 = "t4" in properties.name.lower()
        total_gb = int(total_bytes) / (1024**3)
        if require_t4 and not is_t4:
            raise HardwareError(f"GPU {index} is {properties.name!r}, not a Tesla T4")
        if total_gb < minimum_vram_gb:
            raise HardwareError(
                f"GPU {index} has {total_gb:.1f} GiB, below the "
                f"{minimum_vram_gb:.1f} GiB T4 target"
            )
        gpus.append(
            GPUStatus(
                index=index,
                name=properties.name,
                total_memory_bytes=int(total_bytes),
                free_memory_bytes=int(free_bytes),
                is_t4=is_t4,
                compute_capability=(properties.major, properties.minor),
                multi_processor_count=properties.multi_processor_count,
            )
        )
    return DistributedHardwareInfo(
        gpus=tuple(gpus),
        context=context,
        nccl_available=nccl_available,
        cuda_version=torch.version.cuda,
        torch_version=torch.__version__,
        backend=backend,
    )


def initialize_distributed(
    context: DistributedContext | None = None,
    *,
    backend: str = "nccl",
) -> DistributedContext:
    """Initialise distributed state through Accelerate before loading the model.

    PartialState owns process-group setup and device selection. Transformers'
    Trainer later reuses the same Accelerate state instead of competing with a
    separately managed distributed runtime.
    """
    torch = _require_torch()
    context = context or DistributedContext.from_env()
    if not context.is_distributed:
        if torch.cuda.is_available():
            torch.cuda.set_device(context.local_rank)
        return context
    if not torch.distributed.is_available():
        raise HardwareError("torch.distributed is unavailable")
    if backend == "nccl" and not torch.distributed.is_nccl_available():
        raise HardwareError("NCCL is unavailable; dual-T4 DDP requires NCCL")
    try:
        from accelerate import PartialState
    except ImportError as exc:  # pragma: no cover - training dependency
        raise DependencyError(
            "accelerate is required to initialise the distributed training state"
        ) from exc

    state = PartialState(backend=backend, timeout=timedelta(seconds=1800))
    if not torch.distributed.is_initialized():
        raise HardwareError("Accelerate did not initialise the distributed process group")
    if state.num_processes != context.world_size:
        raise HardwareError(
            f"Accelerate world size {state.num_processes} does not match "
            f"WORLD_SIZE={context.world_size}"
        )
    if state.process_index != context.global_rank:
        raise HardwareError(
            f"Accelerate rank {state.process_index} does not match RANK={context.global_rank}"
        )
    if state.local_process_index != context.local_rank:
        raise HardwareError(
            "Accelerate local rank "
            f"{state.local_process_index} does not match LOCAL_RANK={context.local_rank}"
        )
    device_type = getattr(state.device, "type", None)
    device_index = getattr(state.device, "index", None)
    if device_type != "cuda" or device_index != context.local_rank:
        raise HardwareError(
            f"Accelerate selected {state.device!s}; expected cuda:{context.local_rank}"
        )
    return context


def distributed_barrier() -> None:
    torch = _require_torch()
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        try:
            from accelerate import PartialState
        except ImportError as exc:  # pragma: no cover - training dependency
            raise DependencyError(
                "accelerate is required for distributed process coordination"
            ) from exc
        PartialState().wait_for_everyone()


def destroy_process_group() -> None:
    torch = _require_torch()
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


def _checksum(
    tensors: Sequence[tuple[str, Any]],
) -> dict[str, Any]:
    torch = _require_torch()
    hasher = hashlib.sha256()
    squared = 0.0
    numel = 0
    for name, tensor in tensors:
        value = tensor.detach().to("cpu", dtype=torch.float32).contiguous()
        hasher.update(name.encode("utf-8"))
        hasher.update(value.numpy().tobytes())
        squared += float(torch.sum(value.double() ** 2).item())
        numel += int(value.numel())
    return {
        "sha256": hasher.hexdigest(),
        "tensor_count": len(tensors),
        "numel": numel,
        "l2_norm": math.sqrt(max(0.0, squared)),
    }


def parameter_checksum(model: Any, *, trainable_only: bool = True) -> dict[str, Any]:
    """Checksum of parameters used to prove DDP replicas stay identical."""
    tensors = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if not trainable_only or parameter.requires_grad
    ]
    return _checksum(tensors)


def gradient_checksum(model: Any, *, trainable_only: bool = True) -> dict[str, Any]:
    """Checksum gradients and report missing/non-finite trainable parameters."""
    torch = _require_torch()
    parameters = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if not trainable_only or parameter.requires_grad
    ]
    missing = [name for name, parameter in parameters if parameter.grad is None]
    tensors = [
        (name, parameter.grad)
        for name, parameter in parameters
        if parameter.grad is not None
    ]
    non_finite = [
        name
        for name, gradient in tensors
        if not bool(torch.isfinite(gradient).all().item())
    ]
    nonzero = sum(
        1
        for _, gradient in tensors
        if float(torch.linalg.vector_norm(gradient.detach().float())) > 0.0
    )
    checksum = _checksum(tensors)
    checksum.update(
        {
            "expected_tensor_count": len(parameters),
            "missing_parameter_names": missing,
            "missing_tensor_count": len(missing),
            "finite_tensor_count": len(tensors) - len(non_finite),
            "non_finite_parameter_names": non_finite,
            "non_finite_tensor_count": len(non_finite),
            "nonzero_tensor_count": nonzero,
        }
    )
    return checksum


def gather_checksums(local: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Collect per-rank checksums; returns one item outside distributed runs."""
    torch = _require_torch()
    if (
        not torch.distributed.is_available()
        or not torch.distributed.is_initialized()
        or torch.distributed.get_world_size() <= 1
    ):
        return [dict(local)]
    gathered: list[dict[str, Any] | None] = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(gathered, dict(local))
    return [item for item in gathered if item is not None]


def checksums_match(checksums: Sequence[Mapping[str, Any]], *, key: str = "sha256") -> bool:
    values = [checksum.get(key) for checksum in checksums]
    return bool(values) and all(value is not None and value == values[0] for value in values)


@contextmanager
def measure_vram(label: str) -> Iterator[dict[str, Any]]:
    """Measure allocated/reserved peak GPU memory for one stage."""
    torch = _require_torch()
    result: dict[str, Any] = {"label": label, "cuda_available": torch.cuda.is_available()}
    if not torch.cuda.is_available():
        yield result
        return
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    result["start_allocated_bytes"] = int(torch.cuda.memory_allocated())
    result["start_reserved_bytes"] = int(torch.cuda.memory_reserved())
    started = time.perf_counter()
    try:
        yield result
    finally:
        torch.cuda.synchronize()
        result["duration_seconds"] = time.perf_counter() - started
        result["peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
        result["peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
        result["end_allocated_bytes"] = int(torch.cuda.memory_allocated())
        result["end_reserved_bytes"] = int(torch.cuda.memory_reserved())
        result["peak_allocated_gb"] = result["peak_allocated_bytes"] / (1024**3)
        result["peak_reserved_gb"] = result["peak_reserved_bytes"] / (1024**3)


def _torch_dtype(torch: Any, name: str) -> Any:
    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if name not in mapping:
        raise TrainingError(f"unsupported torch dtype {name!r}")
    return mapping[name]


def build_bitsandbytes_config(spec: QuantizationSpec) -> Any:
    try:
        import bitsandbytes  # noqa: F401
        from transformers import BitsAndBytesConfig
    except ImportError as exc:  # pragma: no cover - GPU-only path
        raise DependencyError(
            "bitsandbytes and transformers are required for 4-bit loading"
        ) from exc
    torch = _require_torch()
    return BitsAndBytesConfig(
        load_in_4bit=spec.load_in_4bit,
        bnb_4bit_quant_type=spec.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=spec.bnb_4bit_use_double_quant,
        bnb_4bit_compute_dtype=_torch_dtype(torch, spec.bnb_4bit_compute_dtype),
    )


def load_tokenizer(spec: ModelSpec) -> Any:
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:  # pragma: no cover - GPU-only path
        raise DependencyError("transformers is required to load the tokenizer") from exc
    tokenizer = AutoTokenizer.from_pretrained(
        spec.model_id,
        revision=spec.revision,
        trust_remote_code=spec.trust_remote_code,
        use_fast=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


@dataclass(frozen=True)
class ModelBundle:
    model: Any
    model_id: str
    revision: str
    resolved_revision: str | None
    load_seconds: float
    parameter_count: int
    trainable_parameter_count: int
    device_map: str
    loaded_device: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "revision": self.revision,
            "resolved_revision": self.resolved_revision,
            "load_seconds": self.load_seconds,
            "parameter_count": self.parameter_count,
            "trainable_parameter_count": self.trainable_parameter_count,
            "device_map": self.device_map,
            "loaded_device": self.loaded_device,
        }


def _model_device(model: Any) -> str:
    try:
        return str(next(model.parameters()).device)
    except StopIteration:  # pragma: no cover - defensive
        return "unknown"


def load_base_model(
    spec: ModelSpec,
    quantization: QuantizationSpec,
    *,
    device_map: str | None = None,
    expected_device_index: int | None = None,
) -> ModelBundle:
    """Load Qwen in 4-bit NF4 on the worker's assigned GPU.

    Under DDP the caller passes ``device_map=f"cuda:{local_rank}"``.  BitsAndBytes
    models must not be moved with ``.to()`` afterwards, so placement is validated
    immediately and fail-fast.
    """
    torch = _require_torch()
    try:
        from transformers import AutoModelForCausalLM
    except ImportError as exc:  # pragma: no cover - GPU-only path
        raise DependencyError("transformers is required to load the model") from exc
    bnb_config = build_bitsandbytes_config(quantization)
    resolved_device_map = spec.device_map if device_map is None else device_map
    started = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        spec.model_id,
        revision=spec.revision,
        trust_remote_code=spec.trust_remote_code,
        quantization_config=bnb_config,
        dtype=_torch_dtype(torch, spec.torch_dtype),
        device_map=resolved_device_map,
        attn_implementation=spec.attn_implementation,
    )
    model.config.use_cache = spec.use_cache
    device = _model_device(model)
    if not device.startswith("cuda"):
        raise HardwareError(
            f"model loaded on {device!r}; Phase 3 refuses CPU fallback"
        )
    if expected_device_index is not None:
        device_index = torch.device(device).index
        if device_index != expected_device_index:
            raise HardwareError(
                f"model loaded on {device!r}, expected cuda:{expected_device_index}"
            )
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    resolved_revision = getattr(model.config, "_commit_hash", None)
    if not resolved_revision:
        requested_revision = spec.revision.lower()
        if len(requested_revision) == 40 and all(
            character in "0123456789abcdef" for character in requested_revision
        ):
            resolved_revision = requested_revision
    return ModelBundle(
        model=model,
        model_id=spec.model_id,
        revision=spec.revision,
        resolved_revision=resolved_revision,
        load_seconds=time.perf_counter() - started,
        parameter_count=int(total),
        trainable_parameter_count=int(trainable),
        device_map=resolved_device_map,
        loaded_device=device,
    )


def find_lora_targets(model: Any, targets: Sequence[str]) -> dict[str, int]:
    """Confirm every configured LoRA target module exists in the model."""
    names = [name for name, _ in model.named_modules()]
    counts: dict[str, int] = {}
    missing: list[str] = []
    for target in targets:
        matches = [name for name in names if name == target or name.endswith(f".{target}")]
        counts[target] = len(matches)
        if not matches:
            missing.append(target)
    if missing:
        raise TrainingError(f"LoRA target modules not found in model: {missing}")
    return counts


@dataclass(frozen=True)
class LoraReport:
    target_modules: tuple[str, ...]
    target_module_counts: Mapping[str, int]
    trainable_parameters: int
    total_parameters: int
    frozen_parameters: int
    trainable_fraction: float
    trainable_tensor_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_modules": list(self.target_modules),
            "target_module_counts": dict(self.target_module_counts),
            "trainable_parameters": self.trainable_parameters,
            "total_parameters": self.total_parameters,
            "frozen_parameters": self.frozen_parameters,
            "trainable_fraction": self.trainable_fraction,
            "trainable_tensor_count": self.trainable_tensor_count,
        }


def inject_lora(
    model: Any,
    spec: LoraSpec,
    *,
    gradient_checkpointing: bool = True,
) -> tuple[Any, LoraReport]:
    """Freeze the base model, inject LoRA and verify trainable parameters."""
    try:
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    except ImportError as exc:  # pragma: no cover - GPU-only path
        raise DependencyError("peft is required for QLoRA training") from exc

    target_counts = find_lora_targets(model, spec.target_modules)
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=gradient_checkpointing,
    )
    lora_config = LoraConfig(
        r=spec.r,
        lora_alpha=spec.alpha,
        lora_dropout=spec.dropout,
        target_modules=list(spec.target_modules),
        bias=spec.bias,
        task_type=spec.task_type,
    )
    model = get_peft_model(model, lora_config)
    model.config.use_cache = False
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable_tensors = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    trainable = sum(parameter.numel() for parameter in trainable_tensors)
    frozen = total - trainable
    if trainable <= 0:
        raise TrainingError("LoRA injection produced no trainable parameters")
    if frozen <= 0:
        raise TrainingError("all parameters are trainable; the base model was not frozen")
    report = LoraReport(
        target_modules=spec.target_modules,
        target_module_counts=target_counts,
        trainable_parameters=int(trainable),
        total_parameters=int(total),
        frozen_parameters=int(frozen),
        trainable_fraction=trainable / total,
        trainable_tensor_count=len(trainable_tensors),
    )
    return model, report


def snapshot_trainable(model: Any) -> dict[str, Any]:
    """Copy trainable parameters to CPU for a post-training delta check."""
    snapshot: dict[str, Any] = {}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            snapshot[name] = parameter.detach().to("cpu", copy=True)
    return snapshot


def parameter_delta_norm(model: Any, snapshot: Mapping[str, Any]) -> dict[str, Any]:
    """Report the L2 norm of changes to trainable parameters."""
    torch = _require_torch()
    squared_delta = 0.0
    squared_base = 0.0
    changed = 0
    compared = 0
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad or name not in snapshot:
            continue
        before = snapshot[name].to(device=parameter.device, dtype=torch.float32)
        after = parameter.detach().to(dtype=torch.float32)
        delta = (after - before).float()
        delta_norm = float(torch.linalg.vector_norm(delta))
        if delta_norm > 0.0:
            changed += 1
        squared_delta += delta_norm**2
        squared_base += float(torch.linalg.vector_norm(before.float())) ** 2
        compared += 1
    l2 = math.sqrt(squared_delta)
    base_l2 = math.sqrt(squared_base)
    return {
        "l2_norm": l2,
        "relative_norm": (l2 / base_l2) if base_l2 > 0.0 else None,
        "changed_parameters": changed,
        "compared_parameters": compared,
    }


class TrainingAudit:
    """Collect finite/nonzero gradient evidence during training steps."""

    def __init__(self) -> None:
        self.steps = 0
        self.losses: list[float] = []
        self.gradient_norms: list[float] = []
        self.all_finite = True
        self.nonzero_steps = 0
        self._finite_steps = 0

    def record(self, model: Any, loss: Any) -> None:
        torch = _require_torch()
        gradients = [
            parameter.grad
            for parameter in model.parameters()
            if parameter.requires_grad and parameter.grad is not None
        ]
        loss_value = float(loss.detach().float().item())
        self.steps += 1
        self.losses.append(loss_value)
        if not gradients:
            self.all_finite = False
            self.gradient_norms.append(0.0)
            return
        squared = 0.0
        finite = True
        for gradient in gradients:
            if not bool(torch.isfinite(gradient).all()):
                finite = False
                break
            squared += float(torch.sum(gradient.detach().float() ** 2))
        if not finite:
            self.all_finite = False
            self.gradient_norms.append(float("nan"))
            return
        self._finite_steps += 1
        norm = math.sqrt(max(0.0, squared))
        self.gradient_norms.append(norm)
        if norm > 0.0:
            self.nonzero_steps += 1

    @property
    def passed(self) -> bool:
        return (
            self.steps > 0
            and self.all_finite
            and self.nonzero_steps > 0
            and self._finite_steps == self.steps
        )

    def to_dict(self) -> dict[str, Any]:
        finite_norms = [norm for norm in self.gradient_norms if math.isfinite(norm)]
        return {
            "steps": self.steps,
            "losses": self.losses,
            "gradient_norms": self.gradient_norms,
            "gradient_norm_min": min(finite_norms) if finite_norms else None,
            "gradient_norm_max": max(finite_norms) if finite_norms else None,
            "gradient_norm_mean": (
                sum(finite_norms) / len(finite_norms) if finite_norms else None
            ),
            "finite_gradients": self.all_finite,
            "nonzero_gradient_steps": self.nonzero_steps,
            "passed": self.passed,
        }


def run_forward_backward_probe(model: Any, batch: Mapping[str, Any]) -> dict[str, Any]:
    """Run one real forward/backward pass and report loss/gradient evidence."""
    torch = _require_torch()
    device = next(model.parameters()).device
    moved = {
        key: value.to(device) if hasattr(value, "to") else value
        for key, value in batch.items()
    }
    model.train()
    model.zero_grad(set_to_none=True)
    outputs = model(**moved)
    loss = outputs.loss
    if loss is None or not bool(torch.isfinite(loss).all()):
        raise TrainingError("forward probe produced a missing or non-finite loss")
    loss.backward()
    audit = TrainingAudit()
    audit.record(model, loss)
    model.zero_grad(set_to_none=True)
    if not audit.passed:
        raise TrainingError("forward/backward probe did not produce finite, nonzero gradients")
    return {"loss": float(loss.detach().float().item()), "audit": audit.to_dict()}


def generate_greedy_ids(
    model: Any,
    tokenizer: Any,
    prompt_ids: Sequence[int],
    max_new_tokens: int,
) -> tuple[int, ...]:
    """Greedy generation used for adapter-reload reproducibility checks."""
    torch = _require_torch()
    model.eval()
    device = next(model.parameters()).device
    input_ids = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    with torch.inference_mode():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            pad_token_id=getattr(tokenizer, "pad_token_id", None),
            eos_token_id=getattr(tokenizer, "eos_token_id", None),
        )
    generated = output[0, input_ids.shape[1] :].detach().cpu().tolist()
    return tuple(int(token) for token in generated)


def verify_adapter_files(adapter_dir: str | Path) -> dict[str, Any]:
    directory = Path(adapter_dir)
    config_path = directory / "adapter_config.json"
    weights = [
        path
        for path in (
            directory / "adapter_model.safetensors",
            directory / "adapter_model.bin",
        )
        if path.exists()
    ]
    if not config_path.exists():
        raise TrainingError(f"missing adapter config: {config_path}")
    if not weights:
        raise TrainingError(f"missing adapter weights in {directory}")
    return {
        "adapter_dir": str(directory),
        "config": str(config_path),
        "weights": [str(path) for path in weights],
        "weight_bytes": sum(path.stat().st_size for path in weights),
        "files": sorted(path.name for path in directory.iterdir()),
    }


def save_adapter(
    model: Any,
    tokenizer: Any,
    adapter_dir: str | Path,
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    directory = Path(adapter_dir)
    directory.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(directory)
    tokenizer.save_pretrained(directory)
    (directory / "adapter_metadata.json").write_text(
        json.dumps(dict(metadata), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return verify_adapter_files(directory)


def reload_adapter_check(
    model: Any,
    tokenizer: Any,
    adapter_dir: str | Path,
    prompt_ids: Sequence[int],
    expected_ids: Sequence[int] | None = None,
    *,
    max_new_tokens: int = 96,
) -> dict[str, Any]:
    """Reload the saved adapter and compare deterministic greedy output.

    ``expected_ids`` is normally the greedy output produced by the in-memory
    adapter immediately before saving.  Comparing it with the reloaded adapter
    proves the saved files, not just generation determinism, reproduce the model.
    """
    try:
        model.load_adapter(str(adapter_dir), adapter_name="reload_check", is_trainable=False)
    except Exception as exc:  # pragma: no cover - GPU-only path
        raise TrainingError(f"failed to reload adapter: {exc}") from exc
    previous = getattr(model, "active_adapter", None)
    try:
        model.set_adapter("reload_check")
        reloaded = generate_greedy_ids(model, tokenizer, prompt_ids, max_new_tokens)
        repeated = generate_greedy_ids(model, tokenizer, prompt_ids, max_new_tokens)
    finally:
        with suppress(Exception):  # pragma: no cover - defensive
            model.delete_adapter("reload_check")
        if previous is not None:
            with suppress(Exception):  # pragma: no cover - defensive
                model.set_adapter(previous)
    reference = tuple(expected_ids) if expected_ids is not None else reloaded
    return {
        "matches_in_memory_adapter": reference == reloaded,
        "deterministic_reload": reloaded == repeated,
        "expected_ids": list(reference),
        "reloaded_ids": list(reloaded),
    }


def _checkpoint_has_resume_state(
    checkpoint: Path,
    expected_world_size: int,
    *,
    require_scaler: bool = False,
) -> bool:
    """Check that model, optimizer, scheduler and rank RNG states are present."""
    optimizer_files = ("optimizer.pt", "optimizer.bin")
    adapter_weight_files = ("adapter_model.safetensors", "adapter_model.bin")
    required = (
        checkpoint / "trainer_state.json",
        checkpoint / "scheduler.pt",
        checkpoint / "adapter_config.json",
    )
    if not all(path.is_file() and path.stat().st_size > 0 for path in required):
        return False
    try:
        adapter_config = json.loads(
            (checkpoint / "adapter_config.json").read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(adapter_config, dict):
        return False
    if not any(
        (checkpoint / name).is_file() and (checkpoint / name).stat().st_size > 0
        for name in optimizer_files
    ):
        return False
    if require_scaler and not (
        (checkpoint / "scaler.pt").is_file()
        and (checkpoint / "scaler.pt").stat().st_size > 0
    ):
        return False
    if not any(
        (checkpoint / name).is_file() and (checkpoint / name).stat().st_size > 0
        for name in adapter_weight_files
    ):
        return False

    rng_names = (
        ("rng_state.pth",)
        if expected_world_size == 1
        else tuple(f"rng_state_{rank}.pth" for rank in range(expected_world_size))
    )
    return all(
        (checkpoint / name).is_file() and (checkpoint / name).stat().st_size > 0
        for name in rng_names
    )


def _checkpoint_state_is_resumable(
    checkpoint: Path,
    expected_step: int,
    expected_world_size: int,
    *,
    require_scaler: bool = False,
) -> bool:
    """Validate Trainer state and every required checkpoint component."""
    if not _checkpoint_has_resume_state(
        checkpoint,
        expected_world_size,
        require_scaler=require_scaler,
    ):
        return False
    try:
        state = json.loads(
            (checkpoint / "trainer_state.json").read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(state, dict):
        return False
    global_step = state.get("global_step")
    max_steps = state.get("max_steps")
    return not (
        type(global_step) is not int
        or type(max_steps) is not int
        or global_step != expected_step
        or global_step <= 0
        or max_steps <= 0
        or global_step >= max_steps
    )


def find_latest_checkpoint(
    parent: str | Path,
    *,
    expected_world_size: int = 1,
    require_scaler: bool = False,
) -> Path | None:
    """Return the newest checkpoint whose Trainer state is safely resumable.

    A process can be interrupted while a checkpoint directory is being written,
    leaving a directory with a larger numeric suffix but incomplete or mismatched
    metadata. A checkpoint at its configured final step is also not an interrupted
    run; it needs a completion record or a fresh rerun, not automatic continuation.
    """
    directory = Path(parent)
    if not directory.exists():
        return None
    candidates: list[tuple[int, Path]] = []
    for child in directory.iterdir():
        if not child.is_dir() or not child.name.startswith("checkpoint-"):
            continue
        suffix = child.name.removeprefix("checkpoint-")
        if not suffix.isdigit():
            continue
        step = int(suffix)
        if _checkpoint_state_is_resumable(
            child,
            step,
            expected_world_size,
            require_scaler=require_scaler,
        ):
            candidates.append((step, child))
    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])[1]


def resolve_resume_checkpoint(
    value: str | bool | None,
    checkpoint_root: str | Path,
    *,
    expected_world_size: int = 1,
    require_scaler: bool = False,
) -> Path | None:
    if value is None or value is False:
        return None
    if value is True or (isinstance(value, str) and value.strip().lower() == "auto"):
        return find_latest_checkpoint(
            checkpoint_root,
            expected_world_size=expected_world_size,
            require_scaler=require_scaler,
        )
    if isinstance(value, str):
        path = Path(value)
        if not path.exists():
            raise TrainingError(f"resume checkpoint does not exist: {path}")
        return path
    raise TrainingError(f"unsupported resume_from_checkpoint value: {value!r}")


def release_model(model: Any | None = None) -> None:
    """Best-effort GPU memory cleanup between notebook stages."""
    torch = _require_torch()
    if model is not None:
        del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
