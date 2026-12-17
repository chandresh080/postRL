"""CPU-only regression tests for the distributed SFT orchestration.

The tests use a fake ``torch`` module and never claim that DDP works without two
physical GPUs.  They cover environment parsing, rank/device assignment, hardware
validation, effective batch arithmetic, TrainingArguments construction, rank-zero
artefact ownership and the torchrun command line.
"""

from __future__ import annotations

import json
import os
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
    preflight,
)
from gridrl.training.sft import (
    SFTError,
    _append_final_parameter_event,
    _clear_fresh_training_state,
    _resolve_torch_optimizer,
    _trainer_classes,
    _training_acceptance_report,
    _validate_resume_provenance,
    batch_fingerprint,
    build_training_arguments,
    class_balanced_completion_loss,
    compute_source_fingerprint,
    inverse_frequency_class_weights,
    resolve_project_root,
    resolve_training_paths,
    write_rank_zero_json,
)

DUAL_CONFIG = Path("configs/gridrl/sft_dual_t4_v3.yaml")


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
        "partial_state": [],
    }

    def get_device_properties(index: int) -> types.SimpleNamespace:
        return _gpu(index, names[index] if index < len(names) else names[-1])

    def get_world_size() -> int:
        return module._world_size

    module._world_size = gpu_count
    module._initialized = False
    module._partial_state_initialized = False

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


def _install_fake_accelerate(
    monkeypatch: pytest.MonkeyPatch,
    fake_torch: types.ModuleType,
) -> None:
    module = types.ModuleType("accelerate")

    class FakePartialState:
        def __init__(self, backend: str, **kwargs: object) -> None:
            fake_torch._calls["partial_state"].append(backend)
            if not fake_torch._partial_state_initialized:
                local_rank = int(os.environ.get("LOCAL_RANK", "0"))
                fake_torch.cuda.set_device(local_rank)
                fake_torch.distributed.init_process_group(
                    backend=backend,
                    init_method="env://",
                    world_size=int(os.environ.get("WORLD_SIZE", "1")),
                    rank=int(os.environ.get("RANK", "0")),
                    **kwargs,
                )
                fake_torch._partial_state_initialized = True
            self.num_processes = fake_torch._world_size
            self.process_index = int(os.environ.get("RANK", "0"))
            self.local_process_index = int(os.environ.get("LOCAL_RANK", "0"))
            self.device = types.SimpleNamespace(
                type="cuda",
                index=self.local_process_index,
            )

        def wait_for_everyone(self) -> None:
            fake_torch._calls["barrier"].append(True)

    module.PartialState = FakePartialState
    monkeypatch.setitem(sys.modules, "accelerate", module)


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


def test_preflight_checks_the_selected_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _fake_torch(names=("NVIDIA A100", "Tesla T4"))
    _install_torch(monkeypatch, fake)

    selected = preflight(
        require_t4=True,
        require_single_gpu=False,
        gpu_index=1,
    )
    assert selected.name == "Tesla T4"
    assert selected.is_t4 is True
    assert selected.count == 2

    with pytest.raises(HardwareError, match="cuda:0"):
        preflight(
            require_t4=True,
            require_single_gpu=False,
            gpu_index=0,
        )


def test_preflight_rejects_out_of_range_gpu_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_torch(monkeypatch, _fake_torch())
    with pytest.raises(HardwareError, match="outside the 2 visible GPU"):
        preflight(require_single_gpu=False, gpu_index=2)


# --- Process-group assignment ---


def test_initialize_distributed_assigns_device_and_reuses_accelerate_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _fake_torch()
    _install_torch(monkeypatch, fake)
    _install_fake_accelerate(monkeypatch, fake)
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    context = DistributedContext(
        local_rank=1, global_rank=1, world_size=2, local_world_size=2
    )
    initialize_distributed(context)
    initialize_distributed(context)
    assert fake._calls["set_device"] == [1]
    assert fake._calls["partial_state"] == ["nccl", "nccl"]
    assert len(fake._calls["init_process_group"]) == 1
    assert fake._calls["init_process_group"][0]["backend"] == "nccl"
    assert fake._calls["init_process_group"][0]["rank"] == 1
    assert fake._calls["init_process_group"][0]["timeout"].total_seconds() == 1800


def test_initialize_distributed_rejects_world_size_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _fake_torch()
    fake._world_size = 1
    _install_torch(monkeypatch, fake)
    _install_fake_accelerate(monkeypatch, fake)
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    with pytest.raises(HardwareError, match="Accelerate world size"):
        initialize_distributed(
            DistributedContext(local_rank=1, global_rank=1, world_size=2)
        )


def test_default_and_configs_pin_the_same_model_revision() -> None:
    expected = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
    from gridrl.training.config import ModelSpec, load_sft_config

    assert ModelSpec().revision == expected
    assert load_sft_config(DUAL_CONFIG, mode="smoke").model.revision == expected
    single = load_sft_config(
        Path("configs/gridrl/sft_single_t4.yaml"),
        mode="smoke",
    )
    assert single.model.revision == expected



# --- Paths, artefacts and configuration ---


def test_dataset_and_output_overrides_are_not_rebased_under_project_root() -> None:
    config = load_sft_config(DUAL_CONFIG, mode="smoke")
    _, dataset, output = resolve_training_paths(
        config,
        Path("/kaggle/working/postrl_src"),
        dataset_dir=Path("/kaggle/working/postrl_data/dual_smoke_v3"),
        output_dir=Path("/kaggle/working/postrl_artifacts/dual_smoke_v3"),
    )
    assert dataset == Path("/kaggle/working/postrl_data/dual_smoke_v3")
    assert output == Path("/kaggle/working/postrl_artifacts/dual_smoke_v3")


def test_configured_paths_are_resolved_against_project_root() -> None:
    config = load_sft_config(DUAL_CONFIG, mode="smoke")
    dataset_config, dataset, output = resolve_training_paths(
        config, Path("/repo")
    )
    assert dataset_config == Path("/repo/configs/gridrl/sft_smoke_v3.yaml")
    assert dataset == Path("/kaggle/working/postrl_data/dual_smoke_v3")
    assert output == Path("/kaggle/working/postrl_artifacts/dual_smoke_v3")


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
            save_only_model=None,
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
    assert values["save_only_model"] is False



def test_loss_recording_trainer_scales_microbatch_loss_for_gradient_accumulation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    accumulation_steps = 4
    gradient = {"value": None}

    class FakeLoss:
        def __init__(self, value: float, gradient_value: float) -> None:
            self.value = value
            self.gradient_value = gradient_value

        def __truediv__(self, divisor: int) -> FakeLoss:
            return FakeLoss(
                self.value / divisor,
                self.gradient_value / divisor,
            )

        def detach(self) -> FakeLoss:
            return self

        def float(self) -> FakeLoss:
            return self

        def item(self) -> float:
            return self.value

        def backward(self) -> None:
            gradient["value"] = self.gradient_value

    class FakeTrainer:
        loss_is_scaled_for_ga: bool | None = None

        def __init__(self, *args, **kwargs) -> None:
            del args, kwargs
            self.current_gradient_accumulation_steps = accumulation_steps
            # Mirrors Trainer's inference for Qwen2's **kwargs forward signature.
            self.model_accepts_loss_kwargs = True

        def training_step(self, model, inputs, num_items_in_batch=None):
            loss = self.compute_loss(
                model,
                inputs,
                num_items_in_batch=num_items_in_batch,
            )
            if self.loss_is_scaled_for_ga is None:
                loss_is_scaled_for_ga = (
                    self.model_accepts_loss_kwargs and num_items_in_batch is not None
                )
            else:
                loss_is_scaled_for_ga = self.loss_is_scaled_for_ga
            if not loss_is_scaled_for_ga:
                loss = loss / self.current_gradient_accumulation_steps
            loss.backward()
            return loss.detach()

    class FakeCallback:
        pass

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.Trainer = FakeTrainer
    fake_transformers.TrainerCallback = FakeCallback
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    def fake_class_balanced_loss(
        logits,
        labels,
        example_feasible,
        *,
        feasible_weight,
        infeasible_weight,
    ) -> FakeLoss:
        assert logits == "logits"
        assert labels == "labels"
        assert example_feasible == "feasible"
        assert feasible_weight == 0.75
        assert infeasible_weight == 1.25
        return FakeLoss(value=8.0, gradient_value=12.0)

    monkeypatch.setattr(
        "gridrl.training.sft.class_balanced_completion_loss",
        fake_class_balanced_loss,
    )

    class FakeModel:
        training = True

        def __call__(self, **kwargs):
            assert kwargs == {"input_ids": "ids", "attention_mask": "mask"}
            return types.SimpleNamespace(logits="logits")

    LossRecordingTrainer, _ = _trainer_classes()
    trainer = LossRecordingTrainer(
        feasible_loss_weight=0.75,
        infeasible_loss_weight=1.25,
    )
    inputs = {
        "input_ids": "ids",
        "attention_mask": "mask",
        "labels": "labels",
        "example_feasible": "feasible",
    }
    scaled_loss = trainer.training_step(
        FakeModel(),
        inputs,
        num_items_in_batch=2,
    )

    assert LossRecordingTrainer.loss_is_scaled_for_ga is False
    assert trainer.training_loss_history == pytest.approx([8.0])
    assert scaled_loss.item() == pytest.approx(8.0 / accumulation_steps)
    assert gradient["value"] == pytest.approx(12.0 / accumulation_steps)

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
    torch = pytest.importorskip("torch")

    class FakeTrainer:
        def __init__(self, *args, **kwargs) -> None:
            del args, kwargs

    class FakeCallback:
        pass

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.Trainer = FakeTrainer
    fake_transformers.TrainerCallback = FakeCallback
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    class FakeModel:
        def __init__(self, training: bool) -> None:
            self.training = training
            self.logits = torch.nn.Parameter(torch.zeros(1, 3, 4))

        def __call__(self, **kwargs):
            assert set(kwargs) == {"input_ids", "attention_mask"}
            return types.SimpleNamespace(logits=self.logits)

    LossRecordingTrainer, _ = _trainer_classes()
    trainer = LossRecordingTrainer(
        feasible_loss_weight=0.75,
        infeasible_loss_weight=1.25,
    )
    inputs = {
        "input_ids": torch.tensor([[1, 2, 3]]),
        "attention_mask": torch.tensor([[1, 1, 1]]),
        "labels": torch.tensor([[-100, 1, 2]]),
        "example_feasible": torch.tensor([True]),
    }

    trainer.compute_loss(FakeModel(training=True), inputs)
    trainer.compute_loss(FakeModel(training=False), inputs)

    assert len(trainer.training_loss_history) == 1
    assert len(trainer.evaluation_loss_history) == 1
    assert all(
        torch.isfinite(torch.tensor(value))
        for value in (
            trainer.training_loss_history + trainer.evaluation_loss_history
        )
    )


def test_inverse_frequency_class_weights_are_mean_one() -> None:
    weights = inverse_frequency_class_weights(70, 30)
    assert weights["feasible"] == pytest.approx(100 / 140)
    assert weights["infeasible"] == pytest.approx(100 / 60)
    assert (70 * weights["feasible"] + 30 * weights["infeasible"]) / 100 == pytest.approx(1.0)
    with pytest.raises(SFTError, match="at least one feasible and one infeasible"):
        inverse_frequency_class_weights(10, 0)


def test_class_balanced_completion_loss_weights_examples_not_tokens() -> None:
    torch = pytest.importorskip("torch")
    logits = torch.zeros(2, 5, 4, requires_grad=True)
    labels = torch.tensor([
        [-100, 1, 2, -100, -100],
        [-100, 1, 2, 3, 1],
    ])
    flags = torch.tensor([True, False])

    loss = class_balanced_completion_loss(
        logits,
        labels,
        flags,
        feasible_weight=0.5,
        infeasible_weight=1.5,
    )
    expected = torch.log(torch.tensor(4.0)) * (0.5 + 1.5) / 2
    assert loss.item() == pytest.approx(expected.item())
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()

def test_batch_fingerprint_distinguishes_rank_batches() -> None:
    first = batch_fingerprint({"input_ids": FakeIdTensor([[1, 2, 3]])})
    second = batch_fingerprint({"input_ids": FakeIdTensor([[4, 5, 6]])})
    assert first is not None and second is not None
    assert first["sha256"] != second["sha256"]
    assert first["shape"] == [1, 3]
    assert batch_fingerprint({}) is None


def _valid_acceptance_inputs():
    config = load_sft_config(DUAL_CONFIG, mode="smoke")
    checksum = {"sha256": "replica-checksum"}
    rank_reports = []
    for rank in range(2):
        gradient = {
            "expected_tensor_count": 2,
            "tensor_count": 2,
            "missing_tensor_count": 0,
            "non_finite_tensor_count": 0,
            "nonzero_tensor_count": 2,
            "l2_norm": 0.25,
        }
        rank_reports.append(
            {
                "rank": rank,
                "local_rank": rank,
                "world_size": 2,
                "device": f"cuda:{rank}",
                "gpu_name": "Tesla T4",
                "parameter_count": 1000,
                "trainable_parameter_count": 10,
                "optimizer_steps": 2,
                "first_batch": {"sha256": f"batch-{rank}"},
                "gradient_sync": [
                    {
                        "synchronised": True,
                        "gradient": gradient,
                        "rank_checksums": [gradient, gradient],
                    },
                    {
                        "synchronised": True,
                        "gradient": gradient,
                        "rank_checksums": [gradient, gradient],
                    },
                ],
                "parameter_checksums": [
                    {
                        "synchronised": True,
                        "parameters": checksum,
                    }
                ],
                "final_parameter_checksum": checksum,
                "peak_allocated_bytes": 1024,
                "peak_reserved_bytes": 2048,
            }
        )
    distributed = {
        "rank_reports": rank_reports,
        "effective_global_batch_size": config.distributed.effective_batch_size,
        "world_size": 2,
        "initial_parameter_checksums": [checksum, checksum],
        "final_parameter_checksums": [checksum, checksum],
        "final_parameter_checksums_complete": True,
        "final_parameter_checksums_match": True,
        "rank_first_batches_distinct": True,
    }
    context = DistributedContext(
        local_rank=0,
        global_rank=0,
        world_size=2,
        local_world_size=2,
    )
    return config, context, distributed


def test_final_parameter_event_is_added_when_resume_step_misses_checksum_interval() -> None:
    periodic_events = [
        {
            "global_step": 490,
            "parameters": {"sha256": "step-490"},
            "rank_checksums": [{"sha256": "step-490"}, {"sha256": "step-490"}],
            "synchronised": True,
        }
    ]
    final = {"sha256": "step-491"}
    ranks = [{"sha256": "step-491"}, {"sha256": "step-491"}]

    _append_final_parameter_event(periodic_events, final, ranks, 491)

    assert len(periodic_events) == 2
    assert periodic_events[-1]["global_step"] == 491
    assert periodic_events[-1]["parameters"] == final
    assert periodic_events[-1]["synchronised"] is True
    assert periodic_events[-1]["final_step"] is True


def test_final_parameter_event_does_not_duplicate_periodic_final_step() -> None:
    final = {"sha256": "step-500"}
    ranks = [{"sha256": "step-500"}, {"sha256": "step-500"}]
    events = [
        {
            "global_step": 500,
            "parameters": final,
            "rank_checksums": ranks,
            "synchronised": True,
        }
    ]

    _append_final_parameter_event(events, final, ranks, 500)

    assert len(events) == 1


def test_training_acceptance_requires_every_ddp_gate() -> None:
    config, context, distributed = _valid_acceptance_inputs()
    result = _training_acceptance_report(
        config,
        context,
        distributed,
        {"device_map": "cuda:0", "loaded_device": "cuda:0"},
        {"trainable_parameters": 10, "trainable_tensor_count": 2},
        [1.5, 1.2],
        {"all_finite": True, "nonzero_hook_calls": 4},
        {"l2_norm": 0.1, "changed_parameters": 2},
        {
            "config": "adapter_config.json",
            "weights": ["adapter_model.safetensors"],
            "weight_bytes": 1024,
        },
        {
            "matches_in_memory_adapter": True,
            "deterministic_reload": True,
        },
        actual_optimizer_steps=2,
        expected_optimizer_steps=2,
    )
    assert result["passed"] is True
    assert result["failures"] == []


def test_training_acceptance_allows_one_remaining_full_resume_step() -> None:
    config, context, distributed = _valid_acceptance_inputs()
    config = load_sft_config(DUAL_CONFIG, mode="full")
    for report in distributed["rank_reports"]:
        report["optimizer_steps"] = 1
    result = _training_acceptance_report(
        config,
        context,
        distributed,
        {"device_map": "cuda:0", "loaded_device": "cuda:0"},
        {"trainable_parameters": 10, "trainable_tensor_count": 2},
        [1.5, 1.2],
        {"all_finite": True, "nonzero_hook_calls": 4},
        {"l2_norm": 0.1, "changed_parameters": 2},
        {
            "config": "adapter_config.json",
            "weights": ["adapter_model.safetensors"],
            "weight_bytes": 1024,
        },
        {
            "matches_in_memory_adapter": True,
            "deterministic_reload": True,
        },
        actual_optimizer_steps=2,
        expected_optimizer_steps=2,
    )
    assert result["passed"] is True


def test_training_acceptance_keeps_two_step_smoke_gate() -> None:
    config, context, distributed = _valid_acceptance_inputs()
    for report in distributed["rank_reports"]:
        report["optimizer_steps"] = 1
    result = _training_acceptance_report(
        config,
        context,
        distributed,
        {"device_map": "cuda:0", "loaded_device": "cuda:0"},
        {"trainable_parameters": 10, "trainable_tensor_count": 2},
        [1.5, 1.2],
        {"all_finite": True, "nonzero_hook_calls": 4},
        {"l2_norm": 0.1, "changed_parameters": 2},
        {
            "config": "adapter_config.json",
            "weights": ["adapter_model.safetensors"],
            "weight_bytes": 1024,
        },
        {
            "matches_in_memory_adapter": True,
            "deterministic_reload": True,
        },
        actual_optimizer_steps=2,
        expected_optimizer_steps=2,
    )
    assert result["passed"] is False
    assert "rank_0_optimizer_steps" in result["failures"]


def test_training_acceptance_rejects_incomplete_optimizer_schedule() -> None:
    config, context, distributed = _valid_acceptance_inputs()
    result = _training_acceptance_report(
        config,
        context,
        distributed,
        {"device_map": "cuda:0", "loaded_device": "cuda:0"},
        {"trainable_parameters": 10, "trainable_tensor_count": 2},
        [1.5, 1.2],
        {"all_finite": True, "nonzero_hook_calls": 4},
        {"l2_norm": 0.1, "changed_parameters": 2},
        {
            "config": "adapter_config.json",
            "weights": ["adapter_model.safetensors"],
            "weight_bytes": 1024,
        },
        {
            "matches_in_memory_adapter": True,
            "deterministic_reload": True,
        },
        actual_optimizer_steps=1,
        expected_optimizer_steps=2,
    )
    assert result["passed"] is False
    assert "training_schedule_completed" in result["failures"]


def test_training_acceptance_rejects_missing_gradients() -> None:
    config, context, distributed = _valid_acceptance_inputs()
    distributed["rank_reports"][1]["gradient_sync"][0]["gradient"][
        "missing_tensor_count"
    ] = 1
    result = _training_acceptance_report(
        config,
        context,
        distributed,
        {"device_map": "cuda:0", "loaded_device": "cuda:0"},
        {"trainable_parameters": 10, "trainable_tensor_count": 2},
        [1.5, 1.2],
        {"all_finite": True, "nonzero_hook_calls": 4},
        {"l2_norm": 0.1, "changed_parameters": 2},
        {
            "config": "adapter_config.json",
            "weights": ["adapter_model.safetensors"],
            "weight_bytes": 1024,
        },
        {
            "matches_in_memory_adapter": True,
            "deterministic_reload": True,
        },
        actual_optimizer_steps=2,
        expected_optimizer_steps=2,
    )
    assert result["passed"] is False
    assert "rank_1_synchronised_gradients" in result["failures"]


# --- Optimizer wrapper compatibility ---


def test_resolve_torch_optimizer_unwraps_accelerate_wrappers() -> None:
    class FakeTorchOptimizer:
        def register_step_pre_hook(self, hook):
            self.hook = hook
            return object()

    class FakeAcceleratedOptimizer:
        def __init__(self, optimizer):
            self.optimizer = optimizer

        # Simulate Accelerate's delegated attribute lookup.
        def __getattr__(self, name):
            return getattr(self.optimizer, name)

    base_optimizer = FakeTorchOptimizer()
    wrapped = FakeAcceleratedOptimizer(FakeAcceleratedOptimizer(base_optimizer))

    assert _resolve_torch_optimizer(wrapped) is base_optimizer


def test_resolve_torch_optimizer_rejects_unknown_wrapper() -> None:
    class UnsupportedOptimizer:
        pass

    with pytest.raises(SFTError, match="underlying torch.optim.Optimizer"):
        _resolve_torch_optimizer(UnsupportedOptimizer())


# --- Torchrun command construction ---


def test_torchrun_command_contains_two_workers_and_overrides() -> None:
    command = build_torchrun_command(
        config="/repo/configs/gridrl/sft_dual_t4_v3.yaml",
        mode="smoke",
        project_root="/repo",
        dataset_dir="/kaggle/working/postrl_data/dual_smoke_v3",
        output_dir="/kaggle/working/postrl_artifacts/dual_smoke_v3",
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
        "/repo/configs/gridrl/sft_dual_t4_v3.yaml",
        "--mode",
        "smoke",
        "--project-root",
        "/repo",
        "--dataset-dir",
        "/kaggle/working/postrl_data/dual_smoke_v3",
        "--output-dir",
        "/kaggle/working/postrl_artifacts/dual_smoke_v3",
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



# --- Checkpoint resume provenance ---


def _resume_fixture(tmp_path: Path):
    config = load_sft_config(DUAL_CONFIG, mode="smoke")
    output = tmp_path / "run"
    checkpoint = output / "checkpoints" / "checkpoint-1"
    checkpoint.mkdir(parents=True)
    (checkpoint / "trainer_state.json").write_text(
        json.dumps({"global_step": 1, "max_steps": 2}), encoding="utf-8"
    )
    for name in (
        "optimizer.pt",
        "scheduler.pt",
        "scaler.pt",
        "adapter_model.safetensors",
        "rng_state_0.pth",
        "rng_state_1.pth",
    ):
        (checkpoint / name).write_bytes(b"checkpoint-state")
    (checkpoint / "adapter_config.json").write_text("{}", encoding="utf-8")
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(
        json.dumps(config.to_dict()), encoding="utf-8"
    )
    manifest = {
        "schema_version": 2,
        "prompt_version": "dispatch-feasibility-first-v3",
        "config_sha256": "generator-config-hash",
        "split_files": {"train": {"path": "train.jsonl", "sha256": "train-hash"}},
    }
    source_fingerprint = {"sha256": "source-hash", "file_count": 3}
    environment = {
        "python_version": "3.11.18",
        "cuda_version": "13.0",
        "packages": {"torch": "2.11.0+cu130", "transformers": "5.20.2"},
    }
    (output / "dataset_audit.json").write_text(
        json.dumps({"manifest": manifest}), encoding="utf-8"
    )
    (output / "source_fingerprint.json").write_text(
        json.dumps(source_fingerprint), encoding="utf-8"
    )
    (output / "environment.json").write_text(
        json.dumps(environment), encoding="utf-8"
    )
    return config, output, checkpoint, manifest, source_fingerprint, environment


def test_resume_provenance_accepts_matching_config_and_dataset(tmp_path: Path) -> None:
    config, output, checkpoint, manifest, source, environment = _resume_fixture(tmp_path)

    _validate_resume_provenance(output, checkpoint, config, manifest, source, environment)


def test_resume_provenance_rejects_missing_optimizer_state(tmp_path: Path) -> None:
    config, output, checkpoint, manifest, source, environment = _resume_fixture(tmp_path)
    (checkpoint / "optimizer.pt").unlink()

    with pytest.raises(SFTError, match="checkpoint is incomplete"):
        _validate_resume_provenance(
            output, checkpoint, config, manifest, source, environment
        )


def test_resume_provenance_rejects_changed_training_config(tmp_path: Path) -> None:
    config, output, checkpoint, manifest, source, environment = _resume_fixture(tmp_path)
    saved = json.loads((output / "config.json").read_text(encoding="utf-8"))
    saved["training"]["learning_rate"] *= 2
    (output / "config.json").write_text(json.dumps(saved), encoding="utf-8")

    with pytest.raises(SFTError, match="configuration differs"):
        _validate_resume_provenance(
            output, checkpoint, config, manifest, source, environment
        )


def test_resume_provenance_rejects_changed_dataset_manifest(tmp_path: Path) -> None:
    config, output, checkpoint, manifest, source, environment = _resume_fixture(tmp_path)
    changed_manifest = {**manifest, "config_sha256": "different-generator-hash"}

    with pytest.raises(SFTError, match="dataset manifest differs"):
        _validate_resume_provenance(
            output, checkpoint, config, changed_manifest, source, environment
        )


def test_resume_provenance_rejects_changed_source_fingerprint(tmp_path: Path) -> None:
    config, output, checkpoint, manifest, source, environment = _resume_fixture(tmp_path)
    changed_source = {**source, "sha256": "different-source-hash"}

    with pytest.raises(SFTError, match="source fingerprint differs"):
        _validate_resume_provenance(
            output, checkpoint, config, manifest, changed_source, environment
        )


def test_resume_provenance_rejects_changed_runtime_packages(tmp_path: Path) -> None:
    config, output, checkpoint, manifest, source, environment = _resume_fixture(tmp_path)
    changed_environment = {
        **environment,
        "packages": {**environment["packages"], "transformers": "5.20.3"},
    }

    with pytest.raises(SFTError, match="runtime environment differs"):
        _validate_resume_provenance(
            output, checkpoint, config, manifest, source, changed_environment
        )


def test_resume_provenance_rejects_checkpoint_max_steps_mismatch(tmp_path: Path) -> None:
    config, output, checkpoint, manifest, source, environment = _resume_fixture(tmp_path)
    (checkpoint / "trainer_state.json").write_text(
        json.dumps({"global_step": 1, "max_steps": 3}), encoding="utf-8"
    )

    with pytest.raises(SFTError, match="max_steps differs from the fixed training schedule"):
        _validate_resume_provenance(
            output, checkpoint, config, manifest, source, environment
        )


def test_resume_provenance_rejects_checkpoint_step_mismatch(tmp_path: Path) -> None:
    config, output, checkpoint, manifest, source, environment = _resume_fixture(tmp_path)
    (checkpoint / "trainer_state.json").write_text(
        json.dumps({"global_step": 9, "max_steps": 100}), encoding="utf-8"
    )

    with pytest.raises(SFTError, match="does not match its directory step"):
        _validate_resume_provenance(
            output, checkpoint, config, manifest, source, environment
        )


def test_resume_provenance_rejects_checkpoint_at_final_step(tmp_path: Path) -> None:
    config, output, checkpoint, manifest, source, environment = _resume_fixture(tmp_path)
    (checkpoint / "trainer_state.json").write_text(
        json.dumps({"global_step": 1, "max_steps": 1}), encoding="utf-8"
    )

    with pytest.raises(SFTError, match="already reached its configured final"):
        _validate_resume_provenance(
            output, checkpoint, config, manifest, source, environment
        )


def test_resume_provenance_rejects_checkpoint_outside_run_directory(tmp_path: Path) -> None:
    config, output, _checkpoint, manifest, source, environment = _resume_fixture(tmp_path)
    external_checkpoint = tmp_path / "external-checkpoint"
    external_checkpoint.mkdir()

    with pytest.raises(SFTError, match="output/checkpoints directory"):
        _validate_resume_provenance(
            output, external_checkpoint, config, manifest, source, environment
        )


def test_source_fingerprint_changes_when_training_code_changes(tmp_path: Path) -> None:
    (tmp_path / "src/gridrl").mkdir(parents=True)
    (tmp_path / "scripts/gridrl").mkdir(parents=True)
    (tmp_path / "configs/gridrl").mkdir(parents=True)
    (tmp_path / "src/gridrl/train.py").write_text("VALUE = 1\n", encoding="utf-8")
    (tmp_path / "scripts/gridrl/train.py").write_text("main()\n", encoding="utf-8")
    (tmp_path / "configs/gridrl/sft.yaml").write_text("seed: 1\n", encoding="utf-8")

    first = compute_source_fingerprint(tmp_path)
    (tmp_path / "src/gridrl/train.py").write_text("VALUE = 2\n", encoding="utf-8")
    second = compute_source_fingerprint(tmp_path)

    assert first["file_count"] == 3
    assert first["sha256"] != second["sha256"]

def test_fresh_overwrite_clears_old_training_state_but_preserves_launcher_logs(
    tmp_path: Path,
) -> None:
    output = tmp_path / "run"
    checkpoint = output / "checkpoints" / "checkpoint-500"
    checkpoint.mkdir(parents=True)
    (checkpoint / "trainer_state.json").write_text("{}", encoding="utf-8")
    adapter = output / "adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"old-adapter")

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
        (output / name).write_text("stale", encoding="utf-8")

    # The torchrun parent process owns these files; clearing the child training
    # state must not unlink its open log or its eventual launch summary.
    (output / "launch.log").write_text("active launch log", encoding="utf-8")
    (output / "launch.json").write_text('{"returncode": 0}', encoding="utf-8")

    _clear_fresh_training_state(output)

    assert not (output / "checkpoints").exists()
    assert not (output / "adapter").exists()
    assert all(not (output / name).exists() for name in stale_files)
    assert (output / "launch.log").read_text(encoding="utf-8") == "active launch log"
    assert (output / "launch.json").read_text(encoding="utf-8") == '{"returncode": 0}'
