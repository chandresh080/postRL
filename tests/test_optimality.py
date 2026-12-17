"""Optimality-gap and summary metric tests."""

from __future__ import annotations

import math

import pytest

from gridrl.environment.solver import solve
from gridrl.evaluation.metrics import (
    OptimalityRecord,
    optimality_gap,
    optimality_quality,
    optimality_record,
    summarise_optimality,
)


def test_gap_of_optimal_solution_is_zero() -> None:
    assert optimality_gap(1140.0, 1140.0) == pytest.approx(0.0)


def test_gap_of_suboptimal_solution() -> None:
    assert optimality_gap(1640.0, 1140.0) == pytest.approx((1640.0 - 1140.0) / 1140.0)


def test_zero_cost_reference_is_handled_separately() -> None:
    assert optimality_gap(0.0, 0.0) == 0.0
    assert optimality_gap(5.0, 0.0) == math.inf
    assert optimality_quality(0.0, 0.0) == 1.0
    assert optimality_quality(5.0, 0.0) == 0.0


def test_quality_is_clamped() -> None:
    assert optimality_quality(1000.0, 1140.0) == 1.0
    assert optimality_quality(5000.0, 1140.0) == 0.0


def test_optimality_record_for_valid_allocation(task_factory, responses) -> None:
    task = task_factory()
    reference = solve(task)
    record = optimality_record(task, responses.from_allocation(reference.allocation), reference)
    assert record.valid is True
    assert record.gap == pytest.approx(0.0)
    assert record.model_cost == pytest.approx(reference.objective_value)
    assert record.excluded_reason is None


def test_optimality_record_excludes_invalid_allocation(task_factory, responses) -> None:
    task = task_factory()
    reference = solve(task)
    record = optimality_record(task, responses.feasible(50, 30, 20, 0), reference)
    assert record.valid is False
    assert record.gap is None
    assert record.excluded_reason == "invalid_allocation"


def test_optimality_record_excludes_predicted_infeasible(task_factory, responses) -> None:
    task = task_factory()
    reference = solve(task)
    record = optimality_record(task, responses.infeasible("unknown"), reference)
    assert record.valid is False
    assert record.excluded_reason == "predicted_infeasible"


def test_optimality_record_excludes_malformed_and_infeasible_tasks(
    task_factory, responses
) -> None:
    task = task_factory()
    reference = solve(task)
    assert optimality_record(task, "not json", reference).excluded_reason == "malformed"

    infeasible_task = task_factory(demand_mw=200.0)
    infeasible_reference = solve(infeasible_task)
    record = optimality_record(infeasible_task, responses.infeasible("unknown"), infeasible_reference)
    assert record.excluded_reason == "infeasible_task"


def test_summary_statistics_and_tolerance() -> None:
    records = [
        OptimalityRecord("a", True, 0.0, 100.0, 100.0, None),
        OptimalityRecord("b", True, 0.10, 110.0, 100.0, None),
        OptimalityRecord("c", True, 0.20, 120.0, 100.0, None),
        OptimalityRecord("d", False, None, None, None, "invalid_allocation"),
        OptimalityRecord("e", False, None, None, None, "infeasible_task"),
        OptimalityRecord("f", False, None, None, None, "malformed"),
    ]
    summary = summarise_optimality(records, tolerance=0.05)
    assert summary.count == 3
    assert summary.eligible_count == 3
    assert summary.mean == pytest.approx(0.10)
    assert summary.median == pytest.approx(0.10)
    assert summary.within_tolerance == 1
    assert summary.within_tolerance_fraction == pytest.approx(1 / 3)
    assert summary.invalid_count == 1
    assert summary.infeasible_count == 1
    assert summary.malformed_count == 1


def test_summary_handles_zero_cost_reference() -> None:
    records = [
        OptimalityRecord("a", True, 0.0, 0.0, 0.0, None),
        OptimalityRecord("b", True, math.inf, 5.0, 0.0, None),
    ]
    summary = summarise_optimality(records)
    assert summary.count == 1
    assert summary.eligible_count == 2
    assert summary.mean == pytest.approx(0.0)
    assert summary.zero_cost_reference_count == 2
    assert summary.zero_cost_nonoptimal_count == 1
    assert summary.within_tolerance == 1
    assert summary.within_tolerance_fraction == pytest.approx(0.5)


def test_summary_with_no_valid_records() -> None:
    summary = summarise_optimality([OptimalityRecord("a", False, None, None, None, "malformed")])
    assert summary.count == 0
    assert summary.eligible_count == 0
    assert summary.mean is None
    assert summary.median is None
    assert summary.within_tolerance_fraction is None
