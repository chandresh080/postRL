"""Configuration tests for the QLoRA SFT workflow."""

from __future__ import annotations

from pathlib import Path

import pytest

from gridrl.config import GeneratorConfig
from gridrl.training.config import (
    SFTConfigError,
    effective_global_batch_size,
    load_sft_config,
    parse_sft_config,
)

CONFIG_PATH = Path("configs/gridrl/sft_experiment.yaml")
DUAL_CONFIG_PATH = Path("configs/gridrl/sft_dual_t4.yaml")


def test_smoke_mode_switches_dataset_and_steps() -> None:
    config = load_sft_config(CONFIG_PATH, mode="smoke")
    assert config.experiment.mode == "smoke"
    assert config.experiment.dataset_config == "configs/gridrl/sft_smoke.yaml"
    assert config.experiment.dataset_dir == "data/gridrl/sft_smoke"
    assert config.training.max_steps == 32
    assert config.training.num_train_epochs == 1.0
    assert config.evaluation.max_examples_per_split == 8


def test_full_mode_switches_dataset_and_epochs() -> None:
    config = load_sft_config(CONFIG_PATH, mode="full")
    assert config.experiment.mode == "full"
    assert config.experiment.dataset_config == "configs/gridrl/sft.yaml"
    assert config.experiment.dataset_dir == "data/gridrl/sft"
    assert config.training.max_steps == -1
    assert config.training.num_train_epochs == 2.0
    assert config.evaluation.max_examples_per_split is None


def test_supported_training_settings() -> None:
    config = load_sft_config(CONFIG_PATH, mode="smoke")
    assert config.model.model_id == "Qwen/Qwen2.5-1.5B-Instruct"
    assert config.model.torch_dtype == "float16"
    assert config.quantization.bnb_4bit_quant_type == "nf4"
    assert config.quantization.bnb_4bit_use_double_quant is True
    assert config.quantization.bnb_4bit_compute_dtype == "float16"
    assert config.lora.r == 8
    assert config.lora.alpha == 16
    assert config.lora.dropout == 0.05
    assert config.lora.target_modules == ("q_proj", "k_proj", "v_proj", "o_proj")
    assert config.lora.task_type == "CAUSAL_LM"
    assert config.training.per_device_train_batch_size == 1
    assert config.training.gradient_accumulation_steps == 8
    assert config.training.learning_rate == 1e-4
    assert config.training.weight_decay == 0.0
    assert config.training.warmup_ratio == 0.03
    assert config.training.max_grad_norm == 0.3
    assert config.training.fp16 is True
    assert config.training.bf16 is False
    assert config.training.gradient_checkpointing is True
    assert config.data.max_seq_length == 680
    assert config.data.max_prompt_tokens == 520
    assert config.data.max_completion_tokens == 128
    assert config.evaluation.do_sample is False
    assert config.evaluation.num_beams == 1


def test_unknown_mode_is_rejected() -> None:
    with pytest.raises(SFTConfigError, match="unknown mode"):
        load_sft_config(CONFIG_PATH, mode="turbo")


def test_missing_mode_mapping_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "experiment:\n  name: x\n  mode: smoke\n"
        "model:\n  model_id: Qwen/Qwen2.5-1.5B-Instruct\n",
        encoding="utf-8",
    )
    with pytest.raises(SFTConfigError, match="available modes"):
        load_sft_config(path)


def test_bf16_is_rejected() -> None:
    data = {
        "experiment": {
            "mode": "smoke",
            "modes": {"smoke": {}},
        },
        "training": {"fp16": True, "bf16": True},
    }
    with pytest.raises(SFTConfigError, match="bf16"):
        parse_sft_config(data)


def test_flash_attention_is_rejected() -> None:
    data = {
        "experiment": {"mode": "smoke", "modes": {"smoke": {}}},
        "model": {"attn_implementation": "flash_attention_2"},
    }
    with pytest.raises(SFTConfigError, match="flash_attention_2"):
        parse_sft_config(data)


def test_unquantised_loading_is_rejected() -> None:
    data = {
        "experiment": {"mode": "smoke", "modes": {"smoke": {}}},
        "quantization": {"load_in_4bit": False},
    }
    with pytest.raises(SFTConfigError, match="load_in_4bit"):
        parse_sft_config(data)


def test_malformed_mode_override_is_rejected() -> None:
    data = {
        "experiment": {
            "mode": "smoke",
            "modes": {"smoke": {"unexpected": 1}},
        }
    }
    with pytest.raises(SFTConfigError, match="unexpected keys"):
        parse_sft_config(data)


def test_resolve_paths_handles_absolute_output(tmp_path: Path) -> None:
    config = load_sft_config(CONFIG_PATH, mode="smoke")
    _, _, output = config.resolve_paths(tmp_path)
    assert output == Path("/kaggle/working/voltrl_artifacts/smoke")


def test_smoke_and_full_dataset_configs_have_expected_sizes() -> None:
    smoke = GeneratorConfig.from_yaml("configs/gridrl/sft_smoke.yaml")
    full = GeneratorConfig.from_yaml("configs/gridrl/sft.yaml")
    assert {name: spec.size for name, spec in smoke.splits.items()} == {
        "train": 32,
        "validation": 8,
        "test": 8,
        "ood_test": 8,
    }
    assert {name: spec.size for name, spec in full.splits.items()} == {
        "train": 2000,
        "validation": 250,
        "test": 500,
        "ood_test": 500,
    }


def test_to_dict_contains_all_sections() -> None:
    config = load_sft_config(CONFIG_PATH, mode="smoke")
    payload = config.to_dict()
    assert set(payload) == {
        "experiment",
        "model",
        "quantization",
        "lora",
        "data",
        "training",
        "distributed",
        "evaluation",
    }
    assert payload["experiment"]["dataset_config"] == "configs/gridrl/sft_smoke.yaml"
    assert "modes" not in payload["experiment"]


def test_single_gpu_config_keeps_distributed_disabled() -> None:
    config = load_sft_config(CONFIG_PATH, mode="smoke")
    assert config.distributed.enabled is False
    assert config.distributed.world_size == 1
    assert config.training.gradient_accumulation_steps == 8
    assert (
        effective_global_batch_size(
            config.training.per_device_train_batch_size,
            config.training.gradient_accumulation_steps,
            config.distributed.world_size,
        )
        == 8
    )


def test_dual_t4_config_preserves_effective_batch() -> None:
    config = load_sft_config(DUAL_CONFIG_PATH, mode="smoke")
    assert config.distributed.enabled is True
    assert config.distributed.backend == "nccl"
    assert config.distributed.world_size == 2
    assert config.distributed.ddp_find_unused_parameters is False
    assert config.training.per_device_train_batch_size == 1
    assert config.training.gradient_accumulation_steps == 4
    assert config.training.max_steps == 2
    assert config.experiment.output_dir.endswith("dual_smoke")
    assert (
        effective_global_batch_size(
            config.training.per_device_train_batch_size,
            config.training.gradient_accumulation_steps,
            config.distributed.world_size,
        )
        == 8
    )


def test_dual_t4_full_mode_uses_full_dataset() -> None:
    config = load_sft_config(DUAL_CONFIG_PATH, mode="full")
    assert config.experiment.dataset_config == "configs/gridrl/sft.yaml"
    assert config.training.num_train_epochs == 2.0
    assert config.training.max_steps == -1
    assert config.experiment.output_dir.endswith("dual_full")


def test_effective_batch_rejects_invalid_inputs() -> None:
    with pytest.raises(SFTConfigError):
        effective_global_batch_size(0, 4, 2)
    with pytest.raises(SFTConfigError):
        effective_global_batch_size(True, 4, 2)


def test_distributed_world_size_must_match_switch() -> None:
    base = {
        "experiment": {"mode": "smoke", "modes": {"smoke": {}}},
    }
    with pytest.raises(SFTConfigError, match="world_size"):
        parse_sft_config(
            {**base, "distributed": {"enabled": True, "world_size": 1}}
        )
    with pytest.raises(SFTConfigError, match="world_size"):
        parse_sft_config(
            {**base, "distributed": {"enabled": False, "world_size": 2}}
        )


def test_distributed_requires_nccl_and_no_unused_parameters() -> None:
    base = {
        "experiment": {"mode": "smoke", "modes": {"smoke": {}}},
    }
    with pytest.raises(SFTConfigError, match="NCCL"):
        parse_sft_config(
            {**base, "distributed": {"enabled": True, "world_size": 2, "backend": "gloo"}}
        )
    with pytest.raises(SFTConfigError, match="ddp_find_unused_parameters"):
        parse_sft_config(
            {
                **base,
                "distributed": {
                    "enabled": True,
                    "world_size": 2,
                    "ddp_find_unused_parameters": True,
                },
            }
        )



def test_v3_dual_t4_config_uses_v3_paths_and_dataset_versions() -> None:
    smoke = load_sft_config("configs/gridrl/sft_dual_t4_v3.yaml", mode="smoke")
    full = load_sft_config("configs/gridrl/sft_dual_t4_v3.yaml", mode="full")

    assert smoke.distributed.world_size == 2
    assert smoke.distributed.backend == "nccl"
    assert smoke.experiment.dataset_config == "configs/gridrl/sft_smoke_v3.yaml"
    assert smoke.experiment.dataset_dir == "/kaggle/working/postrl_data/dual_smoke_v3"
    assert smoke.experiment.output_dir == "/kaggle/working/postrl_artifacts/dual_smoke_v3"

    assert full.experiment.dataset_config == "configs/gridrl/sft_v3.yaml"
    assert full.experiment.dataset_dir == "/kaggle/working/postrl_data/dual_full_v3"
    assert full.experiment.output_dir == "/kaggle/working/postrl_artifacts/dual_full_v3"
    assert full.training.num_train_epochs == 2.0
    assert full.training.max_steps == -1

    smoke_data = GeneratorConfig.from_yaml("configs/gridrl/sft_smoke_v3.yaml")
    full_data = GeneratorConfig.from_yaml("configs/gridrl/sft_v3.yaml")
    assert smoke_data.version == "phase3-sft-smoke-v3"
    assert full_data.version == "phase3-sft-v3"
    assert {name: spec.size for name, spec in smoke_data.splits.items()} == {
        "train": 32,
        "validation": 8,
        "test": 8,
        "ood_test": 8,
    }
    assert {name: spec.size for name, spec in full_data.splits.items()} == {
        "train": 2000,
        "validation": 250,
        "test": 500,
        "ood_test": 500,
    }
