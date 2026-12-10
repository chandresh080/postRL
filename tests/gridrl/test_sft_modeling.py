"""CPU-safe tests for modeling helpers that do not require torch."""

from __future__ import annotations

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
    # Numeric suffix alone is insufficient: interrupted writes can leave an
    # incomplete directory newer than the latest resumable checkpoint.
    (tmp_path / "checkpoint-2" / "trainer_state.json").write_text(
        '{"global_step": 2, "max_steps": 20}', encoding="utf-8"
    )
    (tmp_path / "checkpoint-10" / "trainer_state.json").write_text(
        '{"global_step": 10, "max_steps": 20}', encoding="utf-8"
    )
    # Newer directories that are mismatched or already complete are not
    # valid automatic-resume targets.
    (tmp_path / "checkpoint-15" / "trainer_state.json").write_text(
        '{"global_step": 14, "max_steps": 20}', encoding="utf-8"
    )
    (tmp_path / "checkpoint-18" / "trainer_state.json").write_text(
        '{"global_step": 18, "max_steps": 18}', encoding="utf-8"
    )
    assert find_latest_checkpoint(tmp_path) == tmp_path / "checkpoint-10"


def test_resolve_resume_checkpoint_handles_supported_values(tmp_path: Path) -> None:
    assert resolve_resume_checkpoint(None, tmp_path) is None
    assert resolve_resume_checkpoint(False, tmp_path) is None
    checkpoint = tmp_path / "checkpoint-4"
    checkpoint.mkdir()
    (checkpoint / "trainer_state.json").write_text(
        '{"global_step": 4, "max_steps": 10}', encoding="utf-8"
    )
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
