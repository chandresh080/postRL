"""Optimality-gap metrics for PostRL predictions."""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from ..environment.schema import DEFAULT_TOLERANCE, EnergyTask, SolverResult
from ..environment.validator import validate

COST_EPSILON = 1e-9


def optimality_gap(
    model_cost: float,
    optimal_cost: float,
    epsilon: float = COST_EPSILON,
) -> float:
    """Relative cost excess over the reference optimum.

    A zero-cost reference is handled explicitly: an exact zero-cost solution has
    gap ``0.0``; any positive-cost solution has infinite gap because the relative
    denominator is zero.
    """
    if abs(optimal_cost) <= epsilon:
        return 0.0 if abs(model_cost - optimal_cost) <= epsilon else math.inf
    return (model_cost - optimal_cost) / max(abs(optimal_cost), epsilon)


def optimality_quality(
    model_cost: float,
    optimal_cost: float,
    epsilon: float = COST_EPSILON,
) -> float:
    """Clamp ``1 - gap`` to ``[0, 1]`` for use in rewards."""
    gap = optimality_gap(model_cost, optimal_cost, epsilon)
    if math.isinf(gap):
        return 0.0
    return min(1.0, max(0.0, 1.0 - gap))


@dataclass(frozen=True)
class OptimalityRecord:
    task_id: str
    valid: bool
    gap: float | None
    model_cost: float | None
    optimal_cost: float | None
    excluded_reason: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "valid": self.valid,
            "gap": self.gap,
            "model_cost": self.model_cost,
            "optimal_cost": self.optimal_cost,
            "excluded_reason": self.excluded_reason,
        }


def optimality_record(
    task: EnergyTask,
    raw_response: str,
    reference: SolverResult,
    tolerance: float = DEFAULT_TOLERANCE,
) -> OptimalityRecord:
    """Compute a gap record, excluding anything that is not a valid feasible answer."""
    if not reference.feasible or reference.objective_value is None:
        return OptimalityRecord(task.task_id, False, None, None, None, "infeasible_task")

    validation = validate(task, raw_response, tolerance)
    if not validation.schema_ok:
        return OptimalityRecord(task.task_id, False, None, None, None, "malformed")
    if not validation.task_feasible:
        return OptimalityRecord(task.task_id, False, None, None, None, "task_infeasible")
    if validation.predicted_feasible is not True:
        return OptimalityRecord(task.task_id, False, None, None, None, "predicted_infeasible")
    if not validation.allocation_valid or validation.total_cost is None:
        return OptimalityRecord(task.task_id, False, None, None, None, "invalid_allocation")

    model_cost = validation.total_cost
    optimal_cost = reference.objective_value
    return OptimalityRecord(
        task_id=task.task_id,
        valid=True,
        gap=optimality_gap(model_cost, optimal_cost),
        model_cost=model_cost,
        optimal_cost=optimal_cost,
        excluded_reason=None,
    )


@dataclass(frozen=True)
class OptimalitySummary:
    count: int
    eligible_count: int
    mean: float | None
    median: float | None
    within_tolerance: int
    within_tolerance_fraction: float | None
    tolerance: float
    zero_cost_reference_count: int
    zero_cost_nonoptimal_count: int
    invalid_count: int
    infeasible_count: int
    malformed_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "eligible_count": self.eligible_count,
            "mean": self.mean,
            "median": self.median,
            "within_tolerance": self.within_tolerance,
            "within_tolerance_fraction": self.within_tolerance_fraction,
            "tolerance": self.tolerance,
            "zero_cost_reference_count": self.zero_cost_reference_count,
            "zero_cost_nonoptimal_count": self.zero_cost_nonoptimal_count,
            "invalid_count": self.invalid_count,
            "infeasible_count": self.infeasible_count,
            "malformed_count": self.malformed_count,
        }


def summarise_optimality(
    records: Iterable[OptimalityRecord],
    tolerance: float = 1e-3,
    epsilon: float = COST_EPSILON,
) -> OptimalitySummary:
    """Aggregate gap records, excluding invalid and non-finite cases from the mean."""
    records = list(records)
    gaps: list[float] = []
    within = 0
    zero_cost = 0
    zero_cost_nonoptimal = 0
    invalid = 0
    infeasible = 0
    malformed = 0

    for record in records:
        if record.valid and record.gap is not None:
            if math.isfinite(record.gap):
                gaps.append(record.gap)
                if abs(record.gap) <= tolerance:
                    within += 1
            if record.optimal_cost is not None and abs(record.optimal_cost) <= epsilon:
                zero_cost += 1
                if record.model_cost is not None and abs(
                    record.model_cost - record.optimal_cost
                ) > epsilon:
                    zero_cost_nonoptimal += 1
            continue
        if record.excluded_reason == "invalid_allocation":
            invalid += 1
        elif record.excluded_reason == "infeasible_task":
            infeasible += 1
        else:
            malformed += 1

    count = len(gaps)
    eligible = count + zero_cost_nonoptimal
    return OptimalitySummary(
        count=count,
        eligible_count=eligible,
        mean=statistics.fmean(gaps) if gaps else None,
        median=statistics.median(gaps) if gaps else None,
        within_tolerance=within,
        within_tolerance_fraction=(within / eligible) if eligible else None,
        tolerance=tolerance,
        zero_cost_reference_count=zero_cost,
        zero_cost_nonoptimal_count=zero_cost_nonoptimal,
        invalid_count=invalid,
        infeasible_count=infeasible,
        malformed_count=malformed,
    )
