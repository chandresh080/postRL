"""Metric and comparison tests for base-vs-SFT evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gridrl.environment.solver import solve
from gridrl.environment.validator import validate
from gridrl.evaluation.metrics import optimality_record
from gridrl.evaluation.sft_evaluation import (
    EvaluationError,
    ExampleEvaluation,
    compare_summaries,
    directory_sha256,
    evaluation_directory,
    file_sha256,
    load_summary,
    run_comparison,
    run_evaluation,
    summarise_split,
)
from gridrl.training.modeling import collect_environment
from gridrl.training.sft import compute_source_fingerprint, runtime_fingerprint

REPO_ROOT = Path(__file__).resolve().parents[1]


def make_example(
    task,
    response: str,
    *,
    split: str = "test",
    latency: float = 0.1,
    output_tokens: int = 10,
) -> ExampleEvaluation:
    reference = solve(task)
    validation = validate(task, response)
    optimality = optimality_record(task, response, reference)
    return ExampleEvaluation(
        task_id=task.task_id,
        split=split,
        family=task.family,
        task_feasible=validation.task_feasible,
        predicted_feasible=validation.predicted_feasible,
        predicted_reason=validation.predicted_reason,
        correctness=validation.correctness.value,
        parse_ok=validation.parse_ok,
        schema_ok=validation.schema_ok,
        text_is_clean=validation.text_is_clean,
        allocation_valid=validation.allocation_valid,
        reason_matches=validation.reason_matches,
        task_infeasibility_reason=validation.task_feasibility.reason,
        error_categories=validation.error_categories,
        raw_response=response,
        latency_seconds=latency,
        prompt_tokens=100,
        output_tokens=output_tokens,
        hit_max_new_tokens=False,
        optimality_valid=optimality.valid,
        optimality_gap=optimality.gap,
        model_cost=optimality.model_cost,
        optimal_cost=optimality.optimal_cost,
        excluded_reason=optimality.excluded_reason,
    )


@pytest.fixture
def mixed_results(task_factory, responses) -> list[ExampleEvaluation]:
    feasible_task = task_factory(task_id="feasible")
    feasible_reference = solve(feasible_task)
    infeasible_task = task_factory(task_id="infeasible", demand_mw=200.0)
    return [
        make_example(
            feasible_task,
            responses.from_allocation(feasible_reference.allocation),
            latency=0.2,
            output_tokens=12,
        ),
        make_example(
            feasible_task,
            responses.infeasible("insufficient_generation_capacity"),
            latency=0.3,
            output_tokens=6,
        ),
        make_example(
            infeasible_task,
            responses.feasible(40.0, 30.0, 50.0, 20.0),
            latency=0.4,
            output_tokens=9,
        ),
        make_example(
            feasible_task,
            "not json",
            latency=0.5,
            output_tokens=2,
        ),
    ]


def test_summary_reports_all_requested_rates(mixed_results) -> None:
    summary = summarise_split(
        mixed_results, split="test", model_label="base", max_new_tokens=192
    )
    assert summary["count"] == 4
    assert summary["feasible_task_count"] == 3
    assert summary["infeasible_task_count"] == 1
    assert summary["json_parse_rate"] == 0.75
    assert summary["clean_json_rate"] == 0.75
    assert summary["schema_valid_rate"] == 0.75
    assert summary["allocation_valid_rate"] == 0.25
    assert summary["feasible_claim_rate"] == 0.5
    assert summary["infeasible_claim_rate"] == 0.25
    assert summary["false_feasible_claim_rate"] == 1.0
    assert summary["false_feasible_claim_denominator"] == 1
    assert summary["false_infeasible_claim_rate"] == pytest.approx(1 / 3)
    assert summary["false_infeasible_claim_denominator"] == 3
    assert summary["false_claim_rate"] == 0.5
    assert summary["feasibility_accuracy"] == 0.25
    assert summary["task_valid_response_rate"] == 0.25
    assert summary["strict_task_valid_response_rate"] == 0.25
    assert summary["feasible_task_allocation_valid_rate"] == pytest.approx(1 / 3)
    assert summary["infeasibility_reason_accuracy"] == 0.0
    assert summary["optimality_success_rate"] == pytest.approx(1 / 3)
    assert summary["conditional_optimality_success_rate"] == 1.0
    assert "exact_match_rate" not in summary
    assert summary["optimality"]["count"] == 1
    assert summary["optimality"]["mean"] == 0.0
    assert summary["optimality"]["median"] == 0.0
    assert summary["optimality"]["infeasible_count"] == 1
    assert summary["optimality"]["malformed_count"] == 2
    assert summary["latency_seconds"]["count"] == 4
    assert summary["latency_seconds"]["mean"] == pytest.approx(0.35)
    assert summary["output_tokens"]["mean"] == pytest.approx(7.25)
    assert summary["by_family"]["in_distribution"]["count"] == 4
    assert summary["by_family"]["in_distribution"]["infeasible_task_count"] == 1
    assert summary["by_family"]["in_distribution"]["false_feasible_claim_rate"] == 1.0
    assert summary["decoding"] == {
        "do_sample": False,
        "num_beams": 1,
        "max_new_tokens": 192,
    }


def test_run_evaluation_rejects_adapter_from_different_source(tmp_path: Path) -> None:
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    (adapter / "adapter_metadata.json").write_text(
        json.dumps({
            "model": {
                "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
                "resolved_revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
            },
            "source_fingerprint": {"sha256": "old-source", "file_count": 10},
            "runtime_fingerprint": {},
        }),
        encoding="utf-8",
    )

    with pytest.raises(EvaluationError, match="source fingerprint differs"):
        run_evaluation(
            "configs/sft_dual_t4_v3.yaml",
            model_label="sft",
            mode="smoke",
            adapter_dir=adapter,
            project_root=REPO_ROOT,
        )


def test_run_evaluation_rejects_adapter_from_different_runtime(tmp_path: Path) -> None:
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    project_root = REPO_ROOT
    current_source = compute_source_fingerprint(project_root)
    runtime = runtime_fingerprint(collect_environment())
    changed_runtime = {
        **runtime,
        "packages": {**runtime["packages"], "transformers": "0.0.invalid"},
    }
    (adapter / "adapter_metadata.json").write_text(
        json.dumps({
            "model": {
                "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
                "resolved_revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
            },
            "source_fingerprint": current_source,
            "runtime_fingerprint": changed_runtime,
        }),
        encoding="utf-8",
    )

    with pytest.raises(EvaluationError, match="runtime fingerprint differs"):
        run_evaluation(
            "configs/sft_dual_t4_v3.yaml",
            model_label="sft",
            mode="smoke",
            adapter_dir=adapter,
            project_root=REPO_ROOT,
        )


def test_parseable_prose_is_not_counted_as_clean_json(task_factory, responses) -> None:
    task = task_factory(task_id="strict-json")
    reference = solve(task)
    payload = responses.from_allocation(reference.allocation)
    result = make_example(task, f"Here is the result: {payload}")

    assert result.parse_ok is True
    assert result.schema_ok is True
    assert result.text_is_clean is False

    summary = summarise_split(
        [result], split="test", model_label="sft", max_new_tokens=192
    )
    assert summary["task_valid_response_rate"] == 1.0
    assert summary["clean_json_rate"] == 0.0
    assert summary["strict_task_valid_response_rate"] == 0.0


def test_directory_sha256_is_deterministic_and_content_sensitive(tmp_path: Path) -> None:
    (tmp_path / "nested").mkdir()
    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "nested/adapter.safetensors").write_bytes(b"adapter-v1")
    first = directory_sha256(tmp_path)
    assert first == directory_sha256(tmp_path)

    (tmp_path / "nested/adapter.safetensors").write_bytes(b"adapter-v2")
    assert first != directory_sha256(tmp_path)


def test_empty_results_are_rejected() -> None:
    with pytest.raises(EvaluationError, match="no evaluation results"):
        summarise_split([], split="test", model_label="base", max_new_tokens=192)


def test_compare_summaries_reports_deltas(mixed_results) -> None:
    base = summarise_split(mixed_results, split="test", model_label="base", max_new_tokens=192)
    sft = dict(base)
    sft["model_label"] = "sft"
    sft["feasibility_accuracy"] = 0.75
    sft["false_feasible_claim_rate"] = 0.0
    sft["optimality"] = dict(base["optimality"], mean=0.01)
    comparison = compare_summaries(base, sft, split="test")
    assert comparison["rates"]["feasibility_accuracy"]["delta"] == pytest.approx(0.5)
    assert comparison["rates"]["false_feasible_claim_rate"]["delta"] == pytest.approx(-1.0)
    assert comparison["optimality"]["mean"]["delta"] == pytest.approx(0.01)
    assert comparison["notes"]["gap_direction"] == "lower_is_better"
    assert "in_distribution" in comparison["by_family"]
    assert "strict_task_valid_response_rate" in comparison["by_family"]["in_distribution"]["rates"]
    assert "clean_json_rate" in comparison["by_family"]["in_distribution"]["rates"]


def test_compare_summaries_rejects_different_task_sets(mixed_results) -> None:
    base = summarise_split(mixed_results, split="test", model_label="base", max_new_tokens=192)
    sft = dict(base)
    sft["task_ids"] = ["different"]
    with pytest.raises(EvaluationError, match="same ordered task IDs"):
        compare_summaries(base, sft, split="test")


def _write_comparison_evaluation(
    directory: Path,
    *,
    model_label: str,
    mixed_results: list[ExampleEvaluation],
) -> None:
    directory.mkdir()
    manifest_hash = "synthetic-dataset-manifest"
    artifacts = {}
    source_root = directory.parent / "source_root"
    for folder in ("src/gridrl", "scripts", "configs"):
        (source_root / folder).mkdir(parents=True, exist_ok=True)
    (source_root / "src/gridrl/train.py").write_text(
        "VALUE = 1\\n", encoding="utf-8"
    )
    (source_root / "scripts/train.py").write_text(
        "main()\\n", encoding="utf-8"
    )
    (source_root / "configs/sft.yaml").write_text(
        "seed: 1\\n", encoding="utf-8"
    )
    source_provenance = compute_source_fingerprint(source_root)
    runtime_provenance = runtime_fingerprint(collect_environment())
    task_rows = [item.to_dict() for item in mixed_results]
    for split in ("test", "ood_test"):
        rows = [dict(row, split=split) for row in task_rows]
        summary = summarise_split(
            mixed_results,
            split=split,
            model_label=model_label,
            max_new_tokens=192,
            dataset_manifest_sha256=manifest_hash,
        )
        rows_path = directory / f"{split}.jsonl"
        summary_path = directory / f"{split}_summary.json"
        rows_path.write_text(
            "".join(json.dumps(row) + "\n" for row in rows),
            encoding="utf-8",
        )
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
        artifacts[split] = {
            "rows_sha256": file_sha256(rows_path),
            "summary_sha256": file_sha256(summary_path),
        }

    metadata = {
        "evaluation_schema_version": 2,
        "model_label": model_label,
        "model": {
            "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
            "resolved_revision": "a" * 40,
        },
        "dataset_manifest_sha256": manifest_hash,
        "source_fingerprint": source_provenance,
        "runtime_fingerprint": runtime_provenance,
        "project_root": str(source_root),
        "adapter_dir": None,
        "adapter_sha256": None,
        "splits": ["test", "ood_test"],
        "evaluation_artifacts": artifacts,
    }
    (directory / "evaluation_meta.json").write_text(
        json.dumps(metadata), encoding="utf-8"
    )


def test_run_comparison_writes_and_refuses_overwrite(
    tmp_path: Path, mixed_results
) -> None:
    base_dir = tmp_path / "base"
    sft_dir = tmp_path / "sft"
    _write_comparison_evaluation(
        base_dir, model_label="base", mixed_results=mixed_results
    )
    _write_comparison_evaluation(
        sft_dir, model_label="sft", mixed_results=mixed_results
    )
    output = tmp_path / "comparison.json"
    comparison = run_comparison(base_dir, sft_dir, output_path=output)
    assert set(comparison["splits"]) == {"test", "ood_test"}
    assert output.exists()
    with pytest.raises(EvaluationError, match="refusing to overwrite"):
        run_comparison(base_dir, sft_dir, output_path=output)


def test_run_comparison_rejects_modified_evaluation_artifacts(
    tmp_path: Path, mixed_results
) -> None:
    base_dir = tmp_path / "base"
    sft_dir = tmp_path / "sft"
    _write_comparison_evaluation(
        base_dir, model_label="base", mixed_results=mixed_results
    )
    _write_comparison_evaluation(
        sft_dir, model_label="sft", mixed_results=mixed_results
    )
    with (sft_dir / "test_summary.json").open("a", encoding="utf-8") as handle:
        handle.write(" ")

    with pytest.raises(EvaluationError, match="artifacts changed"):
        run_comparison(
            base_dir,
            sft_dir,
            output_path=tmp_path / "comparison.json",
        )


def test_run_comparison_rejects_changed_source_tree(
    tmp_path: Path, mixed_results
) -> None:
    base_dir = tmp_path / "base"
    sft_dir = tmp_path / "sft"
    _write_comparison_evaluation(
        base_dir, model_label="base", mixed_results=mixed_results
    )
    _write_comparison_evaluation(
        sft_dir, model_label="sft", mixed_results=mixed_results
    )
    source_file = tmp_path / "source_root" / "src/gridrl/train.py"
    source_file.write_text("VALUE = 2\\n", encoding="utf-8")

    with pytest.raises(EvaluationError, match="current source tree/runtime"):
        run_comparison(
            base_dir,
            sft_dir,
            output_path=tmp_path / "comparison.json",
        )


def test_run_comparison_rejects_different_source_or_runtime_provenance(
    tmp_path: Path, mixed_results
) -> None:
    base_dir = tmp_path / "base"
    sft_dir = tmp_path / "sft"
    _write_comparison_evaluation(
        base_dir, model_label="base", mixed_results=mixed_results
    )
    _write_comparison_evaluation(
        sft_dir, model_label="sft", mixed_results=mixed_results
    )
    metadata_path = sft_dir / "evaluation_meta.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["source_fingerprint"] = {"sha256": "different-source", "file_count": 10}
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(EvaluationError, match="source/runtime provenance"):
        run_comparison(
            base_dir,
            sft_dir,
            output_path=tmp_path / "comparison.json",
        )


def test_run_comparison_requires_provenance_metadata(
    tmp_path: Path, mixed_results
) -> None:
    summary = summarise_split(
        mixed_results, split="test", model_label="base", max_new_tokens=192
    )
    base_dir = tmp_path / "base"
    sft_dir = tmp_path / "sft"
    for directory in (base_dir, sft_dir):
        directory.mkdir()
        (directory / "test_summary.json").write_text(
            json.dumps(summary), encoding="utf-8"
        )
        (directory / "test.jsonl").write_text("", encoding="utf-8")

    with pytest.raises(EvaluationError, match="metadata is missing"):
        run_comparison(
            base_dir,
            sft_dir,
            output_path=tmp_path / "comparison.json",
            splits=("test",),
        )


def test_load_summary_missing_file(tmp_path: Path) -> None:
    with pytest.raises(EvaluationError, match="missing evaluation summary"):
        load_summary(tmp_path, "test")


def test_evaluation_directory_layout(tmp_path: Path) -> None:
    assert evaluation_directory(tmp_path, "sft") == tmp_path / "evaluation" / "sft"


def test_example_round_trip(mixed_results) -> None:
    payload = mixed_results[0].to_dict()
    assert payload["task_id"] == "feasible"
    assert payload["split"] == "test"
    assert mixed_results[0].optimality_record().valid is True
