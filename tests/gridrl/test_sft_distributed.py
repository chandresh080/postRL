"""CPU-only regression tests for the distributed SFT orchestration.

The tests use a fake ``torch`` module and never claim that DDP works without two
physical GPUs.  They cover environment parsing, rank/device assignment, hardware
validation, effective batch arithmetic, TrainingArguments construction, rank-zero
artefact ownership and the torchrun command line.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from gridrl.training.config import load_sft_config
from gridrl.training.launch import (
    DistributedLaunchError,
    build_torchrun_command,
)
from gridrl.training.modeling import (
    DistributedContext,
    HardwareError,
    device_map_for_context,
    distributed_preflight,
    initialize_distributed,
)
from gridrl.training.sft import (
    batch_fingerprint,
    build_training_arguments,
    resolve_project_root,
    resolve_training_paths,
    write_rank_zero_json,
    _trainer_classes,
)

DUAL_CONFIG = Path("configs/gridrl/sft_dual_t4.yaml")


def _gpu(index: int, name: str = "Tesla T4") -> types.SimpleNamespace:
    return types.SimpleNamespace(
        name=name,
        major=7,
        minor=5,
        multi_processor_count=40,
        total_memory=16 * 1024**3,
    )


def _fake_torch(
    *,
    gpu_count: int = 2,
    names: tuple[str, ...] = ("Tesla T4", "Tesla T4"),
    nccl: bool = True,
    distributed_available: bool = True,
) -> types.ModuleType:
    module = types.ModuleType("torch")
    module.__version__ = "2.11.0+cu130"
    module.version = types.SimpleNamespace(cuda="13.0")

    calls: dict[str, list[object]] = {
        "set_device": [],
        "init_process_group": [],
        "destroy_process_group": [],
        "barrier": [],
    }

    def get_device_properties(index: int) -> types.SimpleNamespace:
        return _gpu(index, names[index] if index < len(names) else names[-1])

    def get_world_size() -> int:
        return module._world_size

    module._world_size = gpu_count
    module._initialized = False

    def init_process_group(**kwargs: object) -> None:
        calls["init_process_group"].append(kwargs)
        module._initialized = True

    module.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: gpu_count,
        get_device_properties=get_device_properties,
        mem_get_info=lambda index: (14 * 1024**3, 16 * 1024**3),
        set_device=lambda index: calls["set_device"].append(index),
    )
    module.distributed = types.SimpleNamespace(
        is_available=lambda: distributed_available,
        is_nccl_available=lambda: nccl,
        is_initialized=lambda: module._initialized,
        init_process_group=init_process_group,
        get_world_size=get_world_size,
        barrier=lambda: calls["barrier"].append(True),
        destroy_process_group=lambda: calls["destroy_process_group"].append(True),
    )
    module._calls = calls
    return module


def _install_torch(monkeypatch: pytest.MonkeyPatch, fake: types.ModuleType) -> None:
    monkeypatch.setitem(sys.modules, "torch", fake)


# --- Environment and device resolution ---


def test_distributed_context_defaults_to_single_process() -> None:
    context = DistributedContext.from_env({})
    assert context.local_rank == 0
    assert context.global_rank == 0
    assert context.world_size == 1
    assert context.is_distributed is False
    assert context.is_main_process is True


def test_distributed_context_reads_torchrun_environment() -> None:
    context = DistributedContext.from_env(
        {
            "LOCAL_RANK": "1",
            "RANK": "1",
            "WORLD_SIZE": "2",
            "LOCAL_WORLD_SIZE": "2",
        }
    )
    assert context.local_rank == 1
    assert context.global_rank == 1
    assert context.world_size == 2
    assert context.is_distributed is True
    assert context.is_main_process is False


@pytest.mark.parametrize(
    "environment",
    [
        {"WORLD_SIZE": "two"},
        {"WORLD_SIZE": "2", "RANK": "2"},
        {"WORLD_SIZE": "2", "LOCAL_RANK": "2", "LOCAL_WORLD_SIZE": "2"},
        {"WORLD_SIZE": "0"},
    ],
)
def test_distributed_context_rejects_invalid_environment(
    environment: dict[str, str],
) -> None:
    with pytest.raises(HardwareError):
        DistributedContext.from_env(environment)


def test_device_map_targets_local_rank() -> None:
    assert device_map_for_context(DistributedContext(local_rank=0)) == "cuda:0"
    assert device_map_for_context(DistributedContext(local_rank=1)) == "cuda:1"


# --- Hardware validation ---


def test_distributed_preflight_accepts_two_t4s(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _fake_torch()
    _install_torch(monkeypatch, fake)
    hardware = distributed_preflight(
        environ={
            "LOCAL_RANK": "1",
            "RANK": "1",
            "WORLD_SIZE": "2",
            "LOCAL_WORLD_SIZE": "2",
        },
        require_torchrun=True,
    )
    assert hardware.context.local_rank == 1
    assert hardware.context.world_size == 2
    assert hardware.nccl_available is True
    assert len(hardware.gpus) == 2
    assert all(gpu.is_t4 for gpu in hardware.gpus)
    assert "world_size=2" in hardware.summary()


def test_distributed_preflight_rejects_wrong_gpu_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_torch(monkeypatch, _fake_torch(gpu_count=1, names=("Tesla T4",)))
    with pytest.raises(HardwareError, match="exactly 2 visible GPUs"):
        distributed_preflight(environ={"WORLD_SIZE": "2", "LOCAL_WORLD_SIZE": "2"})


def test_distributed_preflight_rejects_non_t4(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_torch(
        monkeypatch,
        _fake_torch(names=("NVIDIA A100-SXM4-40GB", "NVIDIA A100-SXM4-40GB")),
    )
    with pytest.raises(HardwareError, match="not a Tesla T4"):
        distributed_preflight(environ={"WORLD_SIZE": "2", "LOCAL_WORLD_SIZE": "2"})


def test_distributed_preflight_rejects_missing_nccl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_torch(monkeypatch, _fake_torch(nccl=False))
    with pytest.raises(HardwareError, match="NCCL"):
        distributed_preflight(environ={"WORLD_SIZE": "2", "LOCAL_WORLD_SIZE": "2"})


def test_distributed_preflight_requires_torchrun_world_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_torch(monkeypatch, _fake_torch())
    with pytest.raises(HardwareError, match="WORLD_SIZE=2"):
        distributed_preflight(environ={}, require_torchrun=True)


# --- Process-group assignment ---


def test_initialize_distributed_assigns_device_and_initialises_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _fake_torch()
    _install_torch(monkeypatch, fake)
    context = DistributedContext(
        local_rank=1, global_rank=1, world_size=2, local_world_size=2
    )
    initialize_distributed(context)
    initialize_distributed(context)
    assert fake._calls["set_device"] == [1, 1]
    assert len(fake._calls["init_process_group"]) == 1
    assert fake._calls["init_process_group"][0]["backend"] == "nccl"
    assert fake._calls["init_process_group"][0]["rank"] == 1


def test_initialize_distributed_rejects_world_size_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _fake_torch()
    fake._world_size = 1
    _install_torch(monkeypatch, fake)
    with pytest.raises(HardwareError, match="does not match"):
        initialize_distributed(
            DistributedContext(local_rank=1, global_rank=1, world_size=2)
        )


# --- Paths, artefacts and configuration ---


def test_dataset_and_output_overrides_are_not_rebased_under_project_root() -> None:
    config = load_sft_config(DUAL_CONFIG, mode="smoke")
    _, dataset, output = resolve_training_paths(
        config,
        Path("/kaggle/working/voltrl_src"),
        dataset_dir=Path("/kaggle/working/voltrl_data/dual_smoke"),
        output_dir=Path("/kaggle/working/voltrl_artifacts/dual_smoke"),
    )
    assert dataset == Path("/kaggle/working/voltrl_data/dual_smoke")
    assert output == Path("/kaggle/working/voltrl_artifacts/dual_smoke")


def test_configured_paths_are_resolved_against_project_root() -> None:
    config = load_sft_config(DUAL_CONFIG, mode="smoke")
    dataset_config, dataset, output = resolve_training_paths(
        config, Path("/repo")
    )
    assert dataset_config == Path("/repo/configs/gridrl/sft_smoke.yaml")
    assert dataset == Path("/repo/data/gridrl/sft_smoke_dual")
    assert output == Path("/kaggle/working/voltrl_artifacts/dual_smoke")


def test_resolve_project_root_uses_config_location(tmp_path: Path) -> None:
    config_path = tmp_path / "configs" / "gridrl" / "sft.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text("{}", encoding="utf-8")
    assert resolve_project_root(config_path, None) == config_path.resolve().parents[2]
    assert resolve_project_root(config_path, tmp_path / "other") == tmp_path / "other"


def test_rank_zero_owns_shared_artefact_writes(tmp_path: Path) -> None:
    worker = DistributedContext(local_rank=1, global_rank=1, world_size=2)
    shared = tmp_path / "distributed.json"
    write_rank_zero_json(shared, {"rank": 1}, context=worker, overwrite=False)
    assert not shared.exists()

    main = DistributedContext(local_rank=0, global_rank=0, world_size=2)
    write_rank_zero_json(shared, {"rank": 0}, context=main, overwrite=False)
    assert json.loads(shared.read_text(encoding="utf-8")) == {"rank": 0}

    with pytest.raises(RuntimeError, match="refusing to overwrite"):
        write_rank_zero_json(shared, {"rank": 0}, context=main, overwrite=False)


# --- Training arguments ---


def _install_fake_transformers(monkeypatch: pytest.MonkeyPatch) -> type:
    class FakeTrainingArguments:
        def __init__(
            self,
            output_dir=None,
            run_name=None,
            per_device_train_batch_size=None,
            per_device_eval_batch_size=None,
            gradient_accumulation_steps=None,
            learning_rate=None,
            num_train_epochs=None,
            max_steps=None,
            weight_decay=None,
            warmup_ratio=None,
            max_grad_norm=None,
            lr_scheduler_type=None,
            optim=None,
            fp16=None,
            bf16=None,
            gradient_checkpointing=None,
            logging_steps=None,
            eval_strategy=None,
            eval_steps=None,
            save_steps=None,
            save_total_limit=None,
            save_strategy=None,
            logging_strategy=None,
            dataloader_num_workers=None,
            dataloader_pin_memory=None,
            seed=None,
            data_seed=None,
            report_to=None,
            remove_unused_columns=None,
            label_names=None,
            load_best_model_at_end=None,
            save_safetensors=None,
            use_cpu=None,
            fp16_full_eval=None,
            bf16_full_eval=None,
            prediction_loss_only=None,
            gradient_checkpointing_kwargs=None,
            ddp_find_unused_parameters=None,
            ddp_backend=None,
            ddp_timeout=None,
            **kwargs,
        ):
            self.values = dict(locals())
            self.values.pop("self")
            self.values.pop("kwargs")
            self.values.update(kwargs)

    module = types.ModuleType("transformers")
    module.TrainingArguments = FakeTrainingArguments
    monkeypatch.setitem(sys.modules, "transformers", module)
    return FakeTrainingArguments


def test_training_arguments_enable_nccl_ddp(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_transformers(monkeypatch)
    config = load_sft_config(DUAL_CONFIG, mode="smoke")
    arguments = build_training_arguments(config, Path("/kaggle/working/out"))
    values = arguments.values
    assert values["per_device_train_batch_size"] == 1
    assert values["gradient_accumulation_steps"] == 4
    assert values["fp16"] is True
    assert values["bf16"] is False
    assert values["gradient_checkpointing"] is True
    assert values["gradient_checkpointing_kwargs"] == {"use_reentrant": False}
    assert values["ddp_find_unused_parameters"] is False
    assert values["ddp_backend"] == "nccl"
    assert values["eval_strategy"] == "steps"
    assert values["output_dir"].endswith("checkpoints")


class FakeIdTensor:
    def __init__(self, values: list[list[int]]) -> None:
        self._values = values
        self.shape = (len(values), len(values[0]))

    def detach(self) -> FakeIdTensor:
        return self

    def to(self, device: str) -> FakeIdTensor:
        return self

    def tolist(self) -> list[list[int]]:
        return self._values



def test_loss_recording_separates_training_and_evaluation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeLoss:
        def __init__(self, value: float) -> None:
            self.value = value

        def detach(self) -> FakeLoss:
            return self

        def float(self) -> FakeLoss:
            return self

        def item(self) -> float:
            return self.value

    class FakeTrainer:
        def __init__(self, *args, **kwargs) -> None:
            del args, kwargs

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            del model, kwargs
            loss = FakeLoss(inputs["loss"])
            return (loss, {}) if return_outputs else loss

    class FakeCallback:
        pass

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.Trainer = FakeTrainer
    fake_transformers.TrainerCallback = FakeCallback
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    LossRecordingTrainer, _ = _trainer_classes()
    trainer = LossRecordingTrainer()
    training_model = types.SimpleNamespace(training=True)
    evaluation_model = types.SimpleNamespace(training=False)

    trainer.compute_loss(training_model, {"loss": 1.25})
    trainer.compute_loss(evaluation_model, {"loss": 0.75})

    assert trainer.training_loss_history == [1.25]
    assert trainer.evaluation_loss_history == [0.75]

def test_batch_fingerprint_distinguishes_rank_batches() -> None:
    first = batch_fingerprint({"input_ids": FakeIdTensor([[1, 2, 3]])})
    second = batch_fingerprint({"input_ids": FakeIdTensor([[4, 5, 6]])})
    assert first is not None and second is not None
    assert first["sha256"] != second["sha256"]
    assert first["shape"] == [1, 3]
    assert batch_fingerprint({}) is None


# --- Torchrun command construction ---


def test_torchrun_command_contains_two_workers_and_overrides() -> None:
    command = build_torchrun_command(
        config="/repo/configs/gridrl/sft_dual_t4.yaml",
        mode="smoke",
        project_root="/repo",
        dataset_dir="/kaggle/working/voltrl_data/dual_smoke",
        output_dir="/kaggle/working/voltrl_artifacts/dual_smoke",
        resume_from_checkpoint="auto",
        overwrite=True,
        script_path="/repo/scripts/gridrl/train_sft.py",
    )
    assert command[:5] == [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nnodes=1",
    ]
    assert "--nproc-per-node=2" in command
    assert command[6] == "/repo/scripts/gridrl/train_sft.py"
    for value in (
        "/repo/configs/gridrl/sft_dual_t4.yaml",
        "--mode",
        "smoke",
        "--project-root",
        "/repo",
        "--dataset-dir",
        "/kaggle/working/voltrl_data/dual_smoke",
        "--output-dir",
        "/kaggle/working/voltrl_artifacts/dual_smoke",
        "--resume-from-checkpoint",
        "auto",
        "--overwrite",
    ):
        assert value in command


def test_torchrun_command_rejects_invalid_world_size() -> None:
    with pytest.raises(DistributedLaunchError):
        build_torchrun_command(config="c.yaml", nproc_per_node=0)
    with pytest.raises(DistributedLaunchError):
        build_torchrun_command(config="c.yaml", nnodes=0)
