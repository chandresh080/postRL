"""Deterministic dataset generation and leakage-audit tests."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from gridrl.config import INFEASIBLE_FAMILIES, GeneratorConfig
from gridrl.data.dataset import DATASET_SCHEMA_VERSION, PROMPT_VERSION, read_jsonl
from gridrl.data.generate import generate_dataset
from gridrl.data.leakage import check_leakage, configuration_signature
from gridrl.environment.parser import parse_response
from gridrl.environment.solver import solve
from gridrl.environment.validator import check_allocation, independent_feasibility


@pytest.fixture(scope="module")
def smoke_config() -> GeneratorConfig:
    return GeneratorConfig.from_yaml("configs/gridrl/smoke.yaml")


@pytest.fixture(scope="module")
def bundle(smoke_config: GeneratorConfig):
    return generate_dataset(smoke_config)


def test_smoke_config_split_sizes(smoke_config: GeneratorConfig) -> None:
    assert {name: split.size for name, split in smoke_config.splits.items()} == {
        "train": 24,
        "validation": 8,
        "test": 8,
        "ood_test": 8,
    }


def test_identical_seeds_produce_identical_records(smoke_config: GeneratorConfig, bundle) -> None:
    second = generate_dataset(smoke_config)
    assert [record.to_dict() for record in bundle.records] == [
        record.to_dict() for record in second.records
    ]


def test_different_seeds_produce_different_records(smoke_config: GeneratorConfig, bundle) -> None:
    other = generate_dataset(replace(smoke_config, seed=smoke_config.seed + 1))
    first_signatures = {configuration_signature(record.task) for record in bundle.records}
    second_signatures = {configuration_signature(record.task) for record in other.records}
    assert first_signatures != second_signatures


def test_bundle_sizes_and_metadata(bundle) -> None:
    assert {name: len(records) for name, records in bundle.splits.items()} == {
        "train": 24,
        "validation": 8,
        "test": 8,
        "ood_test": 8,
    }
    assert bundle.metadata["generator_version"] == "phase2-smoke-v1"
    assert bundle.metadata["seed"] == bundle.config.seed
    for summary in bundle.metadata["splits"].values():
        assert summary["feasible"] + summary["infeasible"] == summary["size"]


def test_leakage_audit_is_clean(bundle) -> None:
    report = check_leakage(bundle.records)
    assert report.is_clean is True
    assert report.duplicate_ids == []
    assert report.cross_split_configurations == []
    assert report.ood_train_overlap == []
    assert report.target_mismatches == []


def test_both_feasibility_classes_are_present(bundle) -> None:
    labels = {record.reference.feasible for record in bundle.records}
    assert labels == {True, False}
    families = {record.task.family for record in bundle.records}
    assert INFEASIBLE_FAMILIES <= families


def test_solver_verified_labels_and_references(bundle) -> None:
    for record in bundle.records:
        recomputed = solve(record.task, bundle.config.tolerance)
        assert recomputed.feasible == record.reference.feasible
        assert recomputed.infeasibility_reason == record.reference.infeasibility_reason
        feasibility = independent_feasibility(record.task, bundle.config.tolerance)
        assert feasibility.feasible == record.reference.feasible
        assert record.task.feasibility_label == (
            "feasible" if record.reference.feasible else "infeasible"
        )
        if record.reference.feasible:
            assert record.reference.allocation is not None
            assert check_allocation(record.task, record.reference.allocation).valid
        else:
            assert record.reference.allocation is None
            assert record.reference.infeasibility_reason is not None


def test_targets_match_reference(bundle) -> None:
    for record in bundle.records:
        parsed = parse_response(record.target)
        assert parsed.schema_ok is True
        assert parsed.prediction is not None
        assert parsed.prediction.feasible == record.reference.feasible
        if record.reference.feasible:
            assert parsed.prediction.allocation == record.reference.allocation
        else:
            assert parsed.prediction.reason == record.reference.infeasibility_reason


def test_sft_ood_mix_excludes_zero_demand_cases() -> None:
    config = GeneratorConfig.from_yaml("configs/gridrl/sft_smoke.yaml")
    generated = generate_dataset(config)
    train_families = {record.task.family for record in generated.splits["train"]}
    ood_families = {record.task.family for record in generated.splits["ood_test"]}
    assert "zero_demand" in train_families
    assert "zero_demand" not in ood_families


def test_ood_split_is_meaningfully_separated(bundle) -> None:
    train = [record for record in bundle.splits["train"] if record.reference.feasible]
    ood = [record for record in bundle.splits["ood_test"] if record.reference.feasible]
    assert train and ood
    assert max(record.task.demand_mw for record in train) < min(
        record.task.demand_mw for record in ood
    )
    train_signatures = {configuration_signature(record.task) for record in bundle.splits["train"]}
    ood_signatures = {configuration_signature(record.task) for record in bundle.splits["ood_test"]}
    assert train_signatures.isdisjoint(ood_signatures)


def test_all_task_ids_are_globally_unique(bundle) -> None:
    ids = [record.task.task_id for record in bundle.records]
    assert len(ids) == len(set(ids))


def test_writing_and_reading_round_trip(bundle, tmp_path) -> None:
    bundle.write(tmp_path)
    metadata = json.loads((tmp_path / "dataset_meta.json").read_text(encoding="utf-8"))
    manifest = metadata["manifest"]
    assert manifest["schema_version"] == DATASET_SCHEMA_VERSION
    assert manifest["prompt_version"] == PROMPT_VERSION
    assert set(manifest["split_files"]) == set(bundle.splits)
    for split_name, records in bundle.splits.items():
        restored = read_jsonl(tmp_path / f"{split_name}.jsonl")
        assert [record.to_dict() for record in restored] == [
            record.to_dict() for record in records
        ]
