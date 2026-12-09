"""Reference solver tests on analytically known cases."""

from __future__ import annotations

import pytest
from scipy.optimize import OptimizeResult

from gridrl.environment.schema import Allocation, TaskValidationError
from gridrl.environment.solver import SolverError, solve


def test_known_optimal_allocation(task_factory) -> None:
    result = solve(task_factory())
    assert result.feasible is True
    assert result.status == "optimal"
    assert result.infeasibility_reason is None
    assert result.objective_value == pytest.approx(1140.0)
    assert result.allocation == Allocation(40.0, 30.0, 10.0, 20.0)


def test_insufficient_capacity_is_explicitly_infeasible(task_factory) -> None:
    result = solve(task_factory(demand_mw=200.0))
    assert result.feasible is False
    assert result.status == "infeasible"
    assert result.allocation is None
    assert result.objective_value is None
    assert result.infeasibility_reason == "insufficient_generation_capacity"


def test_emissions_can_make_capacity_feasible_task_infeasible(task_factory) -> None:
    result = solve(task_factory(emissions_limit_kg=1000.0))
    assert result.feasible is False
    assert result.infeasibility_reason == "emissions_constraint"


def test_zero_cost_generation(task_factory) -> None:
    task = task_factory(
        solar_cost_per_mwh=0.0,
        wind_cost_per_mwh=0.0,
        conventional_cost_per_mwh=0.0,
        battery_cost_per_mwh=0.0,
    )
    result = solve(task)
    assert result.feasible is True
    assert result.objective_value == pytest.approx(0.0)
    assert result.allocation is not None
    assert result.allocation.total_mw() == pytest.approx(100.0)


def test_zero_demand_returns_zero_allocation(task_factory) -> None:
    result = solve(task_factory(demand_mw=0.0))
    assert result.feasible is True
    assert result.objective_value == pytest.approx(0.0)
    assert result.allocation == Allocation(0.0, 0.0, 0.0, 0.0)


def test_boundary_capacity_forces_every_source_to_its_limit(task_factory) -> None:
    result = solve(task_factory(demand_mw=140.0))
    assert result.feasible is True
    assert result.allocation == Allocation(40.0, 30.0, 50.0, 20.0)


def test_invalid_task_parameters_are_rejected(task_factory) -> None:
    with pytest.raises(TaskValidationError):
        task_factory(demand_mw=-1.0)
    with pytest.raises(TypeError):
        solve({"demand_mw": 1.0})  # type: ignore[arg-type]


def test_numerical_solver_failure_is_not_reported_as_infeasible(task_factory, monkeypatch) -> None:
    def fake_linprog(*args, **kwargs):
        return OptimizeResult(
            status=4,
            success=False,
            message="numerical difficulties",
            x=None,
            fun=None,
            nit=None,
        )

    monkeypatch.setattr("gridrl.environment.solver.linprog", fake_linprog)
    with pytest.raises(SolverError, match="did not solve cleanly"):
        solve(task_factory())


def test_solver_is_deterministic(task_factory) -> None:
    task = task_factory()
    first = solve(task)
    second = solve(task)
    assert first.to_dict() == second.to_dict()
