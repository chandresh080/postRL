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
    evaluation_directory,
    load_summary,
    run_comparison,
    summarise_split,
)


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
    assert summary["decoding"] == {
        "do_sample": False,
        "num_beams": 1,
        "max_new_tokens": 192,
    }
    assert sum(item["count"] for item in summary["by_family"].values()) == 4
    assert sum(
        item["task_valid_response_count"] for item in summary["by_family"].values()
    ) == summary["task_valid_response_count"]
    assert sum(
        item["false_feasible_claim_count"] for item in summary["by_family"].values()
    ) == summary["false_feasible_claim_count"]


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


def test_compare_summaries_rejects_different_task_sets(mixed_results) -> None:
    base = summarise_split(mixed_results, split="test", model_label="base", max_new_tokens=192)
    sft = dict(base)
    sft["task_ids"] = ["different"]
    with pytest.raises(EvaluationError, match="same ordered task IDs"):
        compare_summaries(base, sft, split="test")


def test_run_comparison_writes_and_refuses_overwrite(
    tmp_path: Path, mixed_results
) -> None:
    base = summarise_split(mixed_results, split="test", model_label="base", max_new_tokens=192)
    sft = summarise_split(mixed_results, split="test", model_label="sft", max_new_tokens=192)
    base_dir = tmp_path / "base"
    sft_dir = tmp_path / "sft"
    for directory, summary in ((base_dir, base), (sft_dir, sft)):
        directory.mkdir()
        for split in ("test", "ood_test"):
            (directory / f"{split}_summary.json").write_text(
                json.dumps(summary), encoding="utf-8"
            )
    output = tmp_path / "comparison.json"
    comparison = run_comparison(base_dir, sft_dir, output_path=output)
    assert set(comparison["splits"]) == {"test", "ood_test"}
    assert output.exists()
    with pytest.raises(EvaluationError, match="refusing to overwrite"):
        run_comparison(base_dir, sft_dir, output_path=output)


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
