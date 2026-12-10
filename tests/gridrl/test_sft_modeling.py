"""CPU-safe tests for modeling helpers that do not require torch."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gridrl.training.config import ModelSpec, QuantizationSpec
from gridrl.training.modeling import (
    DependencyError,
    TrainingError,
    build_bitsandbytes_config,
    collect_environment,
    find_latest_checkpoint,
    find_lora_targets,
    load_tokenizer,
    preflight,
    resolve_resume_checkpoint,
    verify_adapter_files,
)


class FakeModel:
    def named_modules(self):
        return [
            ("model.layers.0.self_attn.q_proj", None),
            ("model.layers.0.self_attn.k_proj", None),
            ("model.layers.0.self_attn.v_proj", None),
            ("model.layers.0.self_attn.o_proj", None),
            ("model.layers.0.mlp.gate_proj", None),
        ]


def test_find_lora_targets_counts_matches() -> None:
    counts = find_lora_targets(
        FakeModel(), ("q_proj", "k_proj", "v_proj", "o_proj")
    )
    assert counts == {"q_proj": 1, "k_proj": 1, "v_proj": 1, "o_proj": 1}


def test_find_lora_targets_rejects_missing_module() -> None:
    with pytest.raises(TrainingError, match="not found"):
        find_lora_targets(FakeModel(), ("q_proj", "missing_proj"))


def _write_resumable_checkpoint(
    checkpoint: Path,
    *,
    global_step: int,
    max_steps: int,
    world_size: int = 1,
) -> None:
    checkpoint.mkdir(parents=True, exist_ok=True)
    (checkpoint / "trainer_state.json").write_text(
        json.dumps({"global_step": global_step, "max_steps": max_steps}),
        encoding="utf-8",
    )
    for name in (
        "optimizer.pt",
        "scheduler.pt",
        "scaler.pt",
        "adapter_model.safetensors",
    ):
        (checkpoint / name).write_bytes(b"state")
    (checkpoint / "adapter_config.json").write_text("{}", encoding="utf-8")
    rng_names = (
        ("rng_state.pth",)
        if world_size == 1
        else tuple(f"rng_state_{rank}.pth" for rank in range(world_size))
    )
    for name in rng_names:
        (checkpoint / name).write_bytes(b"rng")


def test_find_latest_checkpoint_uses_numeric_suffix_and_skips_incomplete(
    tmp_path: Path,
) -> None:
    assert find_latest_checkpoint(tmp_path) is None
    for name in (
        "checkpoint-2",
        "checkpoint-10",
        "checkpoint-15",
        "checkpoint-18",
        "checkpoint-20",
        "checkpoint-final",
        "not-a-checkpoint",
    ):
        (tmp_path / name).mkdir()
    # Complete files are required in addition to a matching Trainer state.
    _write_resumable_checkpoint(
        tmp_path / "checkpoint-2", global_step=2, max_steps=20
    )
    _write_resumable_checkpoint(
        tmp_path / "checkpoint-10", global_step=10, max_steps=20
    )
    # Newer directories with a mismatched step or completed schedule are invalid.
    _write_resumable_checkpoint(
        tmp_path / "checkpoint-15", global_step=14, max_steps=20
    )
    _write_resumable_checkpoint(
        tmp_path / "checkpoint-18", global_step=18, max_steps=18
    )
    assert find_latest_checkpoint(tmp_path) == tmp_path / "checkpoint-10"


@pytest.mark.parametrize(
    "missing_file",
    (
        "optimizer.pt",
        "scheduler.pt",
        "adapter_config.json",
        "adapter_model.safetensors",
    ),
)
def test_find_latest_checkpoint_requires_all_model_and_optimizer_state(
    tmp_path: Path,
    missing_file: str,
) -> None:
    checkpoint = tmp_path / "checkpoint-3"
    _write_resumable_checkpoint(checkpoint, global_step=3, max_steps=10)
    (checkpoint / missing_file).unlink()
    assert find_latest_checkpoint(tmp_path) is None


def test_find_latest_checkpoint_requires_fp16_scaler_state(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint-3"
    _write_resumable_checkpoint(checkpoint, global_step=3, max_steps=10)
    (checkpoint / "scaler.pt").unlink()

    assert find_latest_checkpoint(tmp_path) == checkpoint
    assert find_latest_checkpoint(tmp_path, require_scaler=True) is None


def test_find_latest_checkpoint_requires_rng_state_for_every_ddp_rank(
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "checkpoint-3"
    _write_resumable_checkpoint(
        checkpoint, global_step=3, max_steps=10, world_size=2
    )
    (checkpoint / "rng_state_1.pth").unlink()
    assert find_latest_checkpoint(tmp_path, expected_world_size=2) is None

    (checkpoint / "rng_state_1.pth").write_bytes(b"rng")
    assert find_latest_checkpoint(tmp_path, expected_world_size=2) == checkpoint


def test_resolve_resume_checkpoint_handles_supported_values(tmp_path: Path) -> None:
    assert resolve_resume_checkpoint(None, tmp_path) is None
    assert resolve_resume_checkpoint(False, tmp_path) is None
    checkpoint = tmp_path / "checkpoint-4"
    _write_resumable_checkpoint(checkpoint, global_step=4, max_steps=10)
    (tmp_path / "checkpoint-9").mkdir()  # newer but incomplete
    assert resolve_resume_checkpoint(True, tmp_path) == checkpoint
    assert resolve_resume_checkpoint("auto", tmp_path) == checkpoint
    explicit = checkpoint
    assert resolve_resume_checkpoint(str(explicit), tmp_path) == explicit
    with pytest.raises(TrainingError, match="does not exist"):
        resolve_resume_checkpoint(str(tmp_path / "missing"), tmp_path)


def test_verify_adapter_files_reports_weights(tmp_path: Path) -> None:
    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "adapter_model.safetensors").write_bytes(b"abc")
    report = verify_adapter_files(tmp_path)
    assert report["weight_bytes"] == 3
    assert report["files"] == ["adapter_config.json", "adapter_model.safetensors"]


def test_verify_adapter_files_requires_config_and_weights(tmp_path: Path) -> None:
    with pytest.raises(TrainingError, match="missing adapter config"):
        verify_adapter_files(tmp_path)
    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(TrainingError, match="missing adapter weights"):
        verify_adapter_files(tmp_path)


def test_collect_environment_is_safe_without_torch() -> None:
    environment = collect_environment()
    assert "python" in environment
    assert "packages" in environment
    assert "cuda_available" in environment
    assert isinstance(environment["cuda_available"], bool)


def test_gpu_only_entry_points_fail_cleanly_without_torch() -> None:
    with pytest.raises(DependencyError):
        preflight()
    with pytest.raises(DependencyError):
        build_bitsandbytes_config(QuantizationSpec())
    with pytest.raises(DependencyError):
        load_tokenizer(ModelSpec())
