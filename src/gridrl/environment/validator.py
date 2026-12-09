"""Independent constraint validator for PostRL.

The validator never consults the reference solver's stored answer.  Feasibility is
decided by a greedy construction that is exact for this single-interval problem:
because all allocations are non-negative, the minimum achievable emissions for a
given demand are obtained by filling sources in ascending emissions-factor order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .parser import ParseResult, parse_response
from .schema import (
    DEFAULT_TOLERANCE,
    Allocation,
    EnergyTask,
    SolutionClass,
)

CAPACITY_REASON = "insufficient_generation_capacity"
EMISSIONS_REASON = "emissions_constraint"
NO_DISPATCH_REASON = "no_feasible_dispatch"


def _close(a: float, b: float, tolerance: float) -> bool:
    return abs(a - b) <= tolerance * max(1.0, abs(a), abs(b))


def minimum_emissions_kg(
    task: EnergyTask,
    tolerance: float = DEFAULT_TOLERANCE,
) -> float | None:
    """Minimum emissions for exactly meeting demand, ignoring the emissions cap.

    Sources are filled in ascending emissions-factor order.  This is exact for the
    single equality constraint with independent per-source bounds.  Returns
    ``None`` when total capacity cannot meet demand.
    """
    if task.demand_mw <= tolerance:
        return 0.0
    remaining = task.demand_mw
    total = 0.0
    for source in sorted(task.sources(), key=lambda item: (item.emissions_kg_per_mwh, item.name)):
        take = min(source.capacity_mw, remaining)
        total += take * source.emissions_kg_per_mwh
        remaining -= take
        if remaining <= tolerance:
            return total
    return None


@dataclass(frozen=True)
class TaskFeasibility:
    """Independent feasibility verdict for a task."""

    feasible: bool
    reason: str | None
    total_capacity_mw: float
    minimum_emissions_kg: float | None
    capacity_shortfall_mw: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "feasible": self.feasible,
            "reason": self.reason,
            "total_capacity_mw": self.total_capacity_mw,
            "minimum_emissions_kg": self.minimum_emissions_kg,
            "capacity_shortfall_mw": self.capacity_shortfall_mw,
        }


def independent_feasibility(
    task: EnergyTask,
    tolerance: float = DEFAULT_TOLERANCE,
) -> TaskFeasibility:
    """Decide task feasibility without calling the optimiser."""
    total_capacity = task.total_capacity_mw()
    shortfall = max(0.0, task.demand_mw - total_capacity)
    if not _close(total_capacity, task.demand_mw, tolerance) and total_capacity < task.demand_mw:
        return TaskFeasibility(
            feasible=False,
            reason=CAPACITY_REASON,
            total_capacity_mw=total_capacity,
            minimum_emissions_kg=None,
            capacity_shortfall_mw=shortfall,
        )

    if task.emissions_limit_kg is None:
        return TaskFeasibility(
            feasible=True,
            reason=None,
            total_capacity_mw=total_capacity,
            minimum_emissions_kg=None,
            capacity_shortfall_mw=0.0,
        )

    min_emissions = minimum_emissions_kg(task, tolerance)
    if min_emissions is None:
        return TaskFeasibility(
            feasible=False,
            reason=NO_DISPATCH_REASON,
            total_capacity_mw=total_capacity,
            minimum_emissions_kg=None,
            capacity_shortfall_mw=shortfall,
        )
    if min_emissions > task.emissions_limit_kg and not _close(
        min_emissions, task.emissions_limit_kg, tolerance
    ):
        return TaskFeasibility(
            feasible=False,
            reason=EMISSIONS_REASON,
            total_capacity_mw=total_capacity,
            minimum_emissions_kg=min_emissions,
            capacity_shortfall_mw=0.0,
        )
    return TaskFeasibility(
        feasible=True,
        reason=None,
        total_capacity_mw=total_capacity,
        minimum_emissions_kg=min_emissions,
        capacity_shortfall_mw=0.0,
    )


@dataclass(frozen=True)
class AllocationCheck:
    """Physical-constraint diagnostics for one allocation."""

    violations: tuple[str, ...]
    demand_mismatch_mw: float
    total_cost: float
    total_emissions_kg: float

    @property
    def valid(self) -> bool:
        return not self.violations

    def to_dict(self) -> dict[str, Any]:
        return {
            "violations": list(self.violations),
            "demand_mismatch_mw": self.demand_mismatch_mw,
            "total_cost": self.total_cost,
            "total_emissions_kg": self.total_emissions_kg,
            "valid": self.valid,
        }


def check_allocation(
    task: EnergyTask,
    allocation: Allocation,
    tolerance: float = DEFAULT_TOLERANCE,
) -> AllocationCheck:
    """Check physical constraints for an allocation, independent of optimality."""
    violations: list[str] = []
    by_source = allocation.by_source()

    demand_mismatch = allocation.total_mw() - task.demand_mw
    if not _close(allocation.total_mw(), task.demand_mw, tolerance):
        violations.append("demand_mismatch")

    for source in task.sources():
        value = by_source[source.name]
        if value < 0.0 and not _close(value, 0.0, tolerance):
            violations.append(f"negative_allocation:{source.name}")
        if value > source.capacity_mw and not _close(value, source.capacity_mw, tolerance):
            if source.name == "battery":
                violations.append("battery_capacity_exceeded")
            else:
                violations.append(f"capacity_exceeded:{source.name}")

    total_emissions = allocation.emissions_kg(task)
    if task.emissions_limit_kg is not None and not _close(
        total_emissions, task.emissions_limit_kg, tolerance
    ) and total_emissions > task.emissions_limit_kg:
        violations.append("emissions_exceeded")

    return AllocationCheck(
        violations=tuple(violations),
        demand_mismatch_mw=demand_mismatch,
        total_cost=allocation.cost(task),
        total_emissions_kg=total_emissions,
    )


@dataclass(frozen=True)
class ValidationResult:
    """Full diagnostic record for one task/response pair."""

    parse: ParseResult
    task_feasibility: TaskFeasibility
    predicted_feasible: bool | None
    predicted_reason: str | None
    predicted_allocation: Allocation | None
    allocation_check: AllocationCheck | None
    allocation_valid: bool
    reason_matches: bool | None
    correctness: SolutionClass
    error_categories: tuple[str, ...]

    @property
    def parse_ok(self) -> bool:
        return self.parse.parse_ok

    @property
    def schema_ok(self) -> bool:
        return self.parse.schema_ok

    @property
    def text_is_clean(self) -> bool:
        return self.parse.text_is_clean

    @property
    def task_feasible(self) -> bool:
        return self.task_feasibility.feasible

    @property
    def demand_mismatch_mw(self) -> float | None:
        return None if self.allocation_check is None else self.allocation_check.demand_mismatch_mw

    @property
    def total_cost(self) -> float | None:
        return None if self.allocation_check is None else self.allocation_check.total_cost

    @property
    def total_emissions_kg(self) -> float | None:
        return None if self.allocation_check is None else self.allocation_check.total_emissions_kg

    @property
    def constraint_violations(self) -> tuple[str, ...]:
        return () if self.allocation_check is None else self.allocation_check.violations

    def to_dict(self) -> dict[str, Any]:
        return {
            "parse": self.parse.to_dict(),
            "task_feasibility": self.task_feasibility.to_dict(),
            "predicted_feasible": self.predicted_feasible,
            "predicted_reason": self.predicted_reason,
            "predicted_allocation": (
                None if self.predicted_allocation is None else self.predicted_allocation.to_dict()
            ),
            "allocation_check": (
                None if self.allocation_check is None else self.allocation_check.to_dict()
            ),
            "allocation_valid": self.allocation_valid,
            "reason_matches": self.reason_matches,
            "correctness": self.correctness.value,
            "error_categories": list(self.error_categories),
        }


def validate(
    task: EnergyTask,
    raw_response: str,
    tolerance: float = DEFAULT_TOLERANCE,
) -> ValidationResult:
    """Validate a raw model response against a task."""
    parse = parse_response(raw_response)
    feasibility = independent_feasibility(task, tolerance)

    if not parse.schema_ok or parse.prediction is None:
        return ValidationResult(
            parse=parse,
            task_feasibility=feasibility,
            predicted_feasible=None,
            predicted_reason=None,
            predicted_allocation=None,
            allocation_check=None,
            allocation_valid=False,
            reason_matches=None,
            correctness=SolutionClass.MALFORMED,
            error_categories=(() if parse.error is None else (parse.error,)),
        )

    prediction = parse.prediction
    allocation_check: AllocationCheck | None = None
    if prediction.feasible and prediction.allocation is not None:
        allocation_check = check_allocation(task, prediction.allocation, tolerance)
    allocation_valid = bool(
        prediction.feasible and feasibility.feasible and allocation_check is not None
        and allocation_check.valid
    )

    reason_matches: bool | None = None
    errors: list[str] = []

    if prediction.feasible:
        if not feasibility.feasible:
            correctness = SolutionClass.INCORRECT_FEASIBILITY
            errors.append("false_feasible_claim")
        elif allocation_valid:
            correctness = SolutionClass.CORRECT_FEASIBLE_ALLOCATION
        else:
            correctness = SolutionClass.INCORRECT_FEASIBLE_ALLOCATION
    elif feasibility.feasible:
        correctness = SolutionClass.INCORRECT_INFEASIBILITY
        errors.append("false_infeasible_claim")
    else:
        reason_matches = prediction.reason == feasibility.reason
        if reason_matches:
            correctness = SolutionClass.CORRECT_INFEASIBILITY
        else:
            correctness = SolutionClass.INCORRECT_INFEASIBILITY
            errors.append("infeasibility_reason_mismatch")

    if allocation_check is not None:
        errors.extend(allocation_check.violations)

    return ValidationResult(
        parse=parse,
        task_feasibility=feasibility,
        predicted_feasible=prediction.feasible,
        predicted_reason=prediction.reason,
        predicted_allocation=prediction.allocation,
        allocation_check=allocation_check,
        allocation_valid=allocation_valid,
        reason_matches=reason_matches,
        correctness=correctness,
        error_categories=tuple(errors),
    )
