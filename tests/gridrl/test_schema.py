"""Schema tests for PostRL tasks, allocations and solver results."""

from __future__ import annotations

import math

import pytest

from gridrl.environment.schema import (
    Allocation,
    Prediction,
    SolverResult,
    TaskValidationError,
)


def test_task_round_trip(task_factory) -> None:
    task = task_factory()
    restored = type(task).from_dict(task.to_dict())
    assert restored == task
    assert restored.total_capacity_mw() == pytest.approx(140.0)
    assert [source.name for source in restored.sources()] == [
        "solar",
        "wind",
        "conventional",
        "battery",
    ]


def test_task_from_dict_rejects_missing_and_extra(task_factory) -> None:
    payload = task_factory().to_dict()
    del payload["demand_mw"]
    with pytest.raises(TaskValidationError, match="missing"):
        type(task_factory()).from_dict(payload)

    payload = task_factory().to_dict()
    payload["unexpected"] = 1
    with pytest.raises(TaskValidationError, match="unexpected"):
        type(task_factory()).from_dict(payload)


@pytest.mark.parametrize("field", ["demand_mw", "solar_capacity_mw", "conventional_cost_per_mwh"])
def test_task_rejects_negative_values(task_factory, field: str) -> None:
    with pytest.raises(TaskValidationError, match="non-negative"):
        task_factory(**{field: -1.0})


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_task_rejects_non_finite_values(task_factory, value: float) -> None:
    with pytest.raises(TaskValidationError, match="finite"):
        task_factory(demand_mw=value)


def test_task_rejects_unknown_feasibility_label(task_factory) -> None:
    with pytest.raises(TaskValidationError, match="unknown feasibility_label"):
        task_factory(feasibility_label="maybe")


def test_task_requires_reason_consistent_with_label(task_factory) -> None:
    with pytest.raises(TaskValidationError, match="must not have an infeasibility reason"):
        task_factory(feasibility_label="feasible", infeasibility_reason="unknown")
    with pytest.raises(TaskValidationError, match="must have an infeasibility reason"):
        task_factory(feasibility_label="infeasible")


def test_allocation_requires_exact_keys(task_factory) -> None:
    allocation = Allocation(40.0, 30.0, 10.0, 20.0)
    assert allocation.to_dict() == {
        "solar_mw": 40.0,
        "wind_mw": 30.0,
        "conventional_mw": 10.0,
        "battery_mw": 20.0,
    }
    with pytest.raises(TaskValidationError, match="missing"):
        Allocation.from_dict({"solar_mw": 1.0})
    with pytest.raises(TaskValidationError, match="unexpected"):
        Allocation.from_dict({**allocation.to_dict(), "hydro_mw": 1.0})
    with pytest.raises(TaskValidationError, match="finite"):
        Allocation(40.0, 30.0, 10.0, math.nan)


def test_allocation_cost_and_emissions(task_factory) -> None:
    task = task_factory()
    allocation = Allocation(40.0, 30.0, 10.0, 20.0)
    assert allocation.cost(task) == pytest.approx(1140.0)
    assert allocation.emissions_kg(task) == pytest.approx(5370.0)


def test_prediction_serialisation() -> None:
    prediction = Prediction(feasible=True, reason=None, allocation=Allocation(1, 2, 3, 4))
    payload = prediction.to_dict()
    assert payload["feasible"] is True
    assert payload["allocation"]["solar_mw"] == 1.0
    assert Prediction(feasible=False, reason="unknown", allocation=None).to_dict() == {
        "feasible": False,
        "reason": "unknown",
        "allocation": None,
    }


def test_solver_result_invariants() -> None:
    allocation = Allocation(10.0, 10.0, 10.0, 10.0)
    result = SolverResult(True, allocation, 100.0, "optimal", 0, "ok", None)
    assert SolverResult.from_dict(result.to_dict()) == result

    with pytest.raises(TaskValidationError, match="allocation and objective"):
        SolverResult(True, None, None, "optimal", 0, "ok", None)
    with pytest.raises(TaskValidationError, match="must not have an allocation"):
        SolverResult(False, allocation, None, "infeasible", 2, "bad", "unknown")
    with pytest.raises(TaskValidationError, match="documented reason"):
        SolverResult(False, None, None, "infeasible", 2, "bad", None)


def test_solver_result_from_dict_rejects_coercive_types() -> None:
    result = SolverResult(True, Allocation(10.0, 10.0, 10.0, 10.0), 100.0, "optimal", 0, "ok", None)
    payload = result.to_dict()
    payload["feasible"] = "false"
    with pytest.raises(TaskValidationError, match="feasible must be a boolean"):
        SolverResult.from_dict(payload)

    payload = result.to_dict()
    payload["solver_status"] = True
    with pytest.raises(TaskValidationError, match="solver_status must be an integer"):
        SolverResult.from_dict(payload)


def test_solver_result_from_dict_rejects_status_mismatch() -> None:
    result = SolverResult(True, Allocation(10.0, 10.0, 10.0, 10.0), 100.0, "optimal", 0, "ok", None)
    payload = result.to_dict()
    payload["status"] = "infeasible"
    with pytest.raises(TaskValidationError, match="feasible and solver status are inconsistent"):
        SolverResult.from_dict(payload)
