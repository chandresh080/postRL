"""Reference linear-programming solver for PostRL.

The model is a single-interval cost-minimisation dispatch problem::

    minimise    sum_i c_i x_i
    subject to  sum_i x_i = D
                0 <= x_i <= C_i
                sum_i e_i x_i <= E_max     (optional)

``x`` is ordered ``(solar, wind, conventional, battery)``.  Battery discharge is
bounded by ``battery_capacity_mw``; there is no separate redundant battery
variable.  State of charge and multi-period behaviour are intentionally out of
scope.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import linprog

from .schema import DEFAULT_TOLERANCE, Allocation, EnergyTask, SolverResult
from .validator import NO_DISPATCH_REASON, independent_feasibility


class SolverError(RuntimeError):
    """Raised when the linear program fails numerically instead of being infeasible."""


def _coefficients(task: EnergyTask) -> tuple[list[float], list[float], list[float]]:
    sources = task.sources()
    costs = [source.cost_per_mwh for source in sources]
    emissions = [source.emissions_kg_per_mwh for source in sources]
    capacities = [source.capacity_mw for source in sources]
    return costs, emissions, capacities


def solve(task: EnergyTask, tolerance: float = DEFAULT_TOLERANCE) -> SolverResult:
    """Solve one task and return an explicit feasibility result.

    A numerical failure of the solver raises :class:`SolverError`; it is never
    silently reported as an infeasible task.
    """
    if not isinstance(task, EnergyTask):
        raise TypeError("task must be an EnergyTask")

    costs, emissions, capacities = _coefficients(task)
    bounds = [(0.0, capacity) for capacity in capacities]
    a_eq = [[1.0, 1.0, 1.0, 1.0]]
    b_eq = [task.demand_mw]

    a_ub: list[list[float]] | None = None
    b_ub: list[float] | None = None
    if task.emissions_limit_kg is not None:
        a_ub = [emissions]
        b_ub = [task.emissions_limit_kg]

    result = linprog(
        c=np.asarray(costs, dtype=float),
        A_ub=None if a_ub is None else np.asarray(a_ub, dtype=float),
        b_ub=None if b_ub is None else np.asarray(b_ub, dtype=float),
        A_eq=np.asarray(a_eq, dtype=float),
        b_eq=np.asarray(b_eq, dtype=float),
        bounds=bounds,
        method="highs",
    )

    if result.status == 0:
        allocation = Allocation(*(float(value) for value in result.x))
        objective = allocation.cost(task)
        if objective < 0.0 and objective > -1e-9:
            objective = 0.0
        return SolverResult(
            feasible=True,
            allocation=allocation,
            objective_value=objective,
            status="optimal",
            solver_status=int(result.status),
            message=str(result.message),
            infeasibility_reason=None,
            method="highs",
            nit=None if result.nit is None else int(result.nit),
        )

    if result.status == 2:
        feasibility = independent_feasibility(task, tolerance)
        reason = feasibility.reason or NO_DISPATCH_REASON
        return SolverResult(
            feasible=False,
            allocation=None,
            objective_value=None,
            status="infeasible",
            solver_status=int(result.status),
            message=str(result.message),
            infeasibility_reason=reason,
            method="highs",
            nit=None if result.nit is None else int(result.nit),
        )

    raise SolverError(
        "linear program did not solve cleanly: "
        f"status={result.status} message={result.message}"
    )


def solve_to_dict(task: EnergyTask, tolerance: float = DEFAULT_TOLERANCE) -> dict[str, Any]:
    """Convenience wrapper returning a JSON-serialisable solver result."""
    return solve(task, tolerance).to_dict()
