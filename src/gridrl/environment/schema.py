"""Task, allocation, prediction and solver-result schemas for PostRL.

Units
-----
- Demand, capacities and allocation: MW for a one-hour dispatch interval
  (numerically equal to MWh over that interval).
- Generation cost: currency per MWh.
- Emissions factor: kg CO2e per MWh.
- Emissions limit: kg CO2e.
- Objective value: currency.

The schema is deliberately small.  It describes a single dispatch interval and does
not model battery state of charge, charging, ramp rates, minimum up/down times,
transmission limits or unit commitment.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from enum import Enum
from typing import Any

SOURCE_NAMES: tuple[str, ...] = ("solar", "wind", "conventional", "battery")

ALLOCATION_FIELDS: dict[str, str] = {
    "solar": "solar_mw",
    "wind": "wind_mw",
    "conventional": "conventional_mw",
    "battery": "battery_mw",
}
ALLOCATION_KEYS: frozenset[str] = frozenset(ALLOCATION_FIELDS.values())

REASON_CODES: frozenset[str] = frozenset(
    {
        "insufficient_generation_capacity",
        "emissions_constraint",
        "no_feasible_dispatch",
        "unknown",
    }
)
FEASIBILITY_LABELS: frozenset[str] = frozenset({"feasible", "infeasible"})

# Absolute tolerance used for constraint checks and solver diagnostics.  Relative
# tolerance is applied on top of this for quantities whose magnitude is large.
DEFAULT_TOLERANCE: float = 1e-6


class TaskValidationError(ValueError):
    """Raised when a task or solution record violates the schema."""


def _as_finite_float(value: Any, name: str, *, nonnegative: bool = False) -> float:
    """Convert a JSON-like value to a finite float, optionally requiring non-negativity."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TaskValidationError(f"{name} must be a number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise TaskValidationError(f"{name} must be finite, got {value!r}")
    if nonnegative and result < 0.0:
        raise TaskValidationError(f"{name} must be non-negative, got {result!r}")
    return result


def _as_nonempty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TaskValidationError(f"{name} must be a non-empty string")
    return value


@dataclass(frozen=True)
class Source:
    """One generation source in a task."""

    name: str
    capacity_mw: float
    cost_per_mwh: float
    emissions_kg_per_mwh: float


@dataclass(frozen=True)
class EnergyTask:
    """A single-interval energy-allocation task.

    ``feasibility_label`` and ``infeasibility_reason`` are dataset metadata produced by
    the reference solver.  The independent validator must not consult them when deciding
    whether a task is feasible.
    """

    task_id: str
    demand_mw: float
    solar_capacity_mw: float
    wind_capacity_mw: float
    conventional_capacity_mw: float
    battery_capacity_mw: float
    solar_cost_per_mwh: float
    wind_cost_per_mwh: float
    conventional_cost_per_mwh: float
    battery_cost_per_mwh: float
    solar_emissions_kg_per_mwh: float
    wind_emissions_kg_per_mwh: float
    conventional_emissions_kg_per_mwh: float
    battery_emissions_kg_per_mwh: float
    emissions_limit_kg: float | None = None
    split: str = "train"
    family: str = "in_distribution"
    seed: int = 0
    feasibility_label: str | None = None
    infeasibility_reason: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "task_id", _as_nonempty_str(self.task_id, "task_id"))
        object.__setattr__(self, "split", _as_nonempty_str(self.split, "split"))
        object.__setattr__(self, "family", _as_nonempty_str(self.family, "family"))
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise TaskValidationError("seed must be an integer")

        numeric_nonnegative = (
            "demand_mw",
            "solar_capacity_mw",
            "wind_capacity_mw",
            "conventional_capacity_mw",
            "battery_capacity_mw",
            "solar_cost_per_mwh",
            "wind_cost_per_mwh",
            "conventional_cost_per_mwh",
            "battery_cost_per_mwh",
            "solar_emissions_kg_per_mwh",
            "wind_emissions_kg_per_mwh",
            "conventional_emissions_kg_per_mwh",
            "battery_emissions_kg_per_mwh",
        )
        for field_name in numeric_nonnegative:
            object.__setattr__(
                self,
                field_name,
                _as_finite_float(getattr(self, field_name), field_name, nonnegative=True),
            )

        if self.emissions_limit_kg is not None:
            object.__setattr__(
                self,
                "emissions_limit_kg",
                _as_finite_float(self.emissions_limit_kg, "emissions_limit_kg", nonnegative=True),
            )

        if self.feasibility_label is not None and self.feasibility_label not in FEASIBILITY_LABELS:
            raise TaskValidationError(
                f"unknown feasibility_label {self.feasibility_label!r}; "
                f"expected one of {sorted(FEASIBILITY_LABELS)}"
            )
        if self.infeasibility_reason is not None and self.infeasibility_reason not in REASON_CODES:
            raise TaskValidationError(
                f"unknown infeasibility_reason {self.infeasibility_reason!r}; "
                f"expected one of {sorted(REASON_CODES)}"
            )
        if self.feasibility_label == "feasible" and self.infeasibility_reason is not None:
            raise TaskValidationError("feasible task must not have an infeasibility reason")
        if self.feasibility_label == "infeasible" and self.infeasibility_reason is None:
            raise TaskValidationError("infeasible task must have an infeasibility reason")

    def sources(self) -> tuple[Source, ...]:
        """Return sources in canonical variable order."""
        return (
            Source("solar", self.solar_capacity_mw, self.solar_cost_per_mwh, self.solar_emissions_kg_per_mwh),
            Source("wind", self.wind_capacity_mw, self.wind_cost_per_mwh, self.wind_emissions_kg_per_mwh),
            Source(
                "conventional",
                self.conventional_capacity_mw,
                self.conventional_cost_per_mwh,
                self.conventional_emissions_kg_per_mwh,
            ),
            Source(
                "battery",
                self.battery_capacity_mw,
                self.battery_cost_per_mwh,
                self.battery_emissions_kg_per_mwh,
            ),
        )

    def total_capacity_mw(self) -> float:
        return sum(source.capacity_mw for source in self.sources())

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "demand_mw": self.demand_mw,
            "solar_capacity_mw": self.solar_capacity_mw,
            "wind_capacity_mw": self.wind_capacity_mw,
            "conventional_capacity_mw": self.conventional_capacity_mw,
            "battery_capacity_mw": self.battery_capacity_mw,
            "solar_cost_per_mwh": self.solar_cost_per_mwh,
            "wind_cost_per_mwh": self.wind_cost_per_mwh,
            "conventional_cost_per_mwh": self.conventional_cost_per_mwh,
            "battery_cost_per_mwh": self.battery_cost_per_mwh,
            "solar_emissions_kg_per_mwh": self.solar_emissions_kg_per_mwh,
            "wind_emissions_kg_per_mwh": self.wind_emissions_kg_per_mwh,
            "conventional_emissions_kg_per_mwh": self.conventional_emissions_kg_per_mwh,
            "battery_emissions_kg_per_mwh": self.battery_emissions_kg_per_mwh,
            "emissions_limit_kg": self.emissions_limit_kg,
            "split": self.split,
            "family": self.family,
            "seed": self.seed,
            "feasibility_label": self.feasibility_label,
            "infeasibility_reason": self.infeasibility_reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EnergyTask:
        expected = {field.name for field in fields(cls)}
        missing = sorted(expected - set(data))
        extra = sorted(set(data) - expected)
        if missing or extra:
            raise TaskValidationError(
                f"task schema mismatch: missing={missing}, unexpected={extra}"
            )
        try:
            return cls(**dict(data))
        except TypeError as exc:
            raise TaskValidationError(f"invalid task record: {exc}") from exc


@dataclass(frozen=True)
class Allocation:
    """A proposed or reference dispatch allocation.

    Negative values are permitted at construction so the validator can report them as
    physical violations rather than losing them at the parsing stage.
    """

    solar_mw: float
    wind_mw: float
    conventional_mw: float
    battery_mw: float

    def __post_init__(self) -> None:
        for field_name in ALLOCATION_KEYS:
            object.__setattr__(
                self,
                field_name,
                _as_finite_float(getattr(self, field_name), field_name),
            )

    def to_dict(self) -> dict[str, float]:
        return {field_name: getattr(self, field_name) for field_name in ALLOCATION_FIELDS.values()}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Allocation:
        missing = sorted(ALLOCATION_KEYS - set(data))
        extra = sorted(set(data) - ALLOCATION_KEYS)
        if missing or extra:
            raise TaskValidationError(
                f"allocation schema mismatch: missing={missing}, unexpected={extra}"
            )
        return cls(**{key: data[key] for key in ALLOCATION_KEYS})

    def by_source(self) -> dict[str, float]:
        return {source: getattr(self, field_name) for source, field_name in ALLOCATION_FIELDS.items()}

    def total_mw(self) -> float:
        return sum(self.by_source().values())

    def cost(self, task: EnergyTask) -> float:
        return sum(
            self.by_source()[source.name] * source.cost_per_mwh for source in task.sources()
        )

    def emissions_kg(self, task: EnergyTask) -> float:
        return sum(
            self.by_source()[source.name] * source.emissions_kg_per_mwh
            for source in task.sources()
        )

    def is_nonnegative(self, tolerance: float = 0.0) -> bool:
        return all(value >= -tolerance for value in self.by_source().values())


@dataclass(frozen=True)
class Prediction:
    """A schema-valid model prediction."""

    feasible: bool
    reason: str | None
    allocation: Allocation | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "feasible": self.feasible,
            "reason": self.reason,
            "allocation": None if self.allocation is None else self.allocation.to_dict(),
        }


class SolutionClass(str, Enum):
    """Outcome of comparing a model response with the task's independently checked truth."""

    MALFORMED = "malformed"
    CORRECT_FEASIBLE_ALLOCATION = "correct_feasible_allocation"
    INCORRECT_FEASIBLE_ALLOCATION = "incorrect_feasible_allocation"
    INCORRECT_INFEASIBILITY = "incorrect_infeasibility"
    INCORRECT_FEASIBILITY = "incorrect_feasibility"
    CORRECT_INFEASIBILITY = "correct_infeasibility"


@dataclass(frozen=True)
class SolverResult:
    """Reference linear-programming result for one task."""

    feasible: bool
    allocation: Allocation | None
    objective_value: float | None
    status: str
    solver_status: int
    message: str
    infeasibility_reason: str | None
    method: str = "highs"
    nit: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.feasible, bool):
            raise TaskValidationError("feasible must be a boolean")
        if self.status not in {"optimal", "infeasible"}:
            raise TaskValidationError(f"unknown solver status {self.status!r}")
        if self.feasible != (self.status == "optimal"):
            raise TaskValidationError("feasible and solver status are inconsistent")
        if not isinstance(self.solver_status, int) or isinstance(self.solver_status, bool):
            raise TaskValidationError("solver_status must be an integer")
        if not isinstance(self.message, str) or not isinstance(self.method, str) or not self.method:
            raise TaskValidationError("message and method must be strings; method must be non-empty")
        if self.nit is not None and (
            not isinstance(self.nit, int) or isinstance(self.nit, bool) or self.nit < 0
        ):
            raise TaskValidationError("nit must be a non-negative integer or null")
        if self.feasible:
            if self.allocation is None or self.objective_value is None:
                raise TaskValidationError("feasible solver result requires allocation and objective")
            if self.infeasibility_reason is not None:
                raise TaskValidationError("feasible solver result must not have an infeasibility reason")
            object.__setattr__(
                self,
                "objective_value",
                _as_finite_float(self.objective_value, "objective_value", nonnegative=True),
            )
            if not self.allocation.is_nonnegative(tolerance=1e-7):
                raise TaskValidationError("reference allocation must be non-negative")
        else:
            if self.allocation is not None or self.objective_value is not None:
                raise TaskValidationError("infeasible solver result must not have an allocation or objective")
            if self.infeasibility_reason not in REASON_CODES:
                raise TaskValidationError(
                    "infeasible solver result requires a documented reason code"
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "feasible": self.feasible,
            "allocation": None if self.allocation is None else self.allocation.to_dict(),
            "objective_value": self.objective_value,
            "status": self.status,
            "solver_status": self.solver_status,
            "message": self.message,
            "infeasibility_reason": self.infeasibility_reason,
            "method": self.method,
            "nit": self.nit,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SolverResult:
        expected = {field.name for field in fields(cls)}
        missing = sorted(expected - set(data))
        extra = sorted(set(data) - expected)
        if missing or extra:
            raise TaskValidationError(
                f"solver result schema mismatch: missing={missing}, unexpected={extra}"
            )
        feasible = data["feasible"]
        solver_status = data["solver_status"]
        status = data["status"]
        message = data["message"]
        method = data["method"]
        nit = data["nit"]
        reason = data["infeasibility_reason"]
        if not isinstance(feasible, bool):
            raise TaskValidationError("feasible must be a boolean")
        if not isinstance(status, str):
            raise TaskValidationError("status must be a string")
        if not isinstance(solver_status, int) or isinstance(solver_status, bool):
            raise TaskValidationError("solver_status must be an integer")
        if not isinstance(message, str) or not isinstance(method, str):
            raise TaskValidationError("message and method must be strings")
        if nit is not None and (not isinstance(nit, int) or isinstance(nit, bool)):
            raise TaskValidationError("nit must be an integer or null")
        if reason is not None and not isinstance(reason, str):
            raise TaskValidationError("infeasibility_reason must be a string or null")
        allocation = data["allocation"]
        if allocation is not None and not isinstance(allocation, Mapping):
            raise TaskValidationError("allocation must be an object or null")
        return cls(
            feasible=feasible,
            allocation=None if allocation is None else Allocation.from_dict(allocation),
            objective_value=data["objective_value"],
            status=status,
            solver_status=solver_status,
            message=message,
            infeasibility_reason=reason,
            method=method,
            nit=nit,
        )
