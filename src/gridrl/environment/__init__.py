"""Energy-allocation environment: schema, parser, solver and validator."""

from .parser import ParseResult, parse_response
from .schema import (
    ALLOCATION_KEYS,
    DEFAULT_TOLERANCE,
    REASON_CODES,
    Allocation,
    EnergyTask,
    Prediction,
    SolutionClass,
    SolverResult,
    TaskValidationError,
)
from .solver import SolverError, solve
from .validator import (
    AllocationCheck,
    ValidationResult,
    check_allocation,
    independent_feasibility,
    minimum_emissions_kg,
    validate,
)

__all__ = [
    "ALLOCATION_KEYS",
    "DEFAULT_TOLERANCE",
    "REASON_CODES",
    "Allocation",
    "AllocationCheck",
    "EnergyTask",
    "ParseResult",
    "Prediction",
    "SolutionClass",
    "SolverError",
    "SolverResult",
    "TaskValidationError",
    "ValidationResult",
    "check_allocation",
    "independent_feasibility",
    "minimum_emissions_kg",
    "parse_response",
    "solve",
    "validate",
]
