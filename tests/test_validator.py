"""Independent validator and parser tests."""

from __future__ import annotations

import pytest

from gridrl.environment.schema import Allocation, SolutionClass
from gridrl.environment.validator import independent_feasibility, validate


def test_correct_optimal_feasible_allocation(task_factory, responses) -> None:
    result = validate(task_factory(), responses.feasible(40, 30, 10, 20))
    assert result.schema_ok is True
    assert result.allocation_valid is True
    assert result.constraint_violations == ()
    assert result.correctness is SolutionClass.CORRECT_FEASIBLE_ALLOCATION
    assert result.total_cost == pytest.approx(1140.0)
    assert result.total_emissions_kg == pytest.approx(5370.0)
    assert result.demand_mismatch_mw == pytest.approx(0.0)


def test_valid_but_suboptimal_allocation_remains_valid(task_factory, responses) -> None:
    result = validate(task_factory(), responses.feasible(40, 30, 30, 0))
    assert result.allocation_valid is True
    assert result.correctness is SolutionClass.CORRECT_FEASIBLE_ALLOCATION
    assert result.total_cost == pytest.approx(1640.0)


def test_incorrect_demand_is_a_constraint_violation(task_factory, responses) -> None:
    result = validate(task_factory(), responses.feasible(40, 30, 20, 0))
    assert result.allocation_valid is False
    assert result.correctness is SolutionClass.INCORRECT_FEASIBLE_ALLOCATION
    assert "demand_mismatch" in result.constraint_violations


def test_negative_generation_is_reported(task_factory, responses) -> None:
    result = validate(task_factory(), responses.feasible(-10, 30, 50, 30))
    assert result.allocation_valid is False
    assert any(
        violation.startswith("negative_allocation:") for violation in result.constraint_violations
    )


def test_solar_capacity_violation_is_reported(task_factory, responses) -> None:
    result = validate(task_factory(), responses.feasible(50, 30, 20, 0))
    assert "capacity_exceeded:solar" in result.constraint_violations


def test_battery_capacity_violation_is_reported(task_factory, responses) -> None:
    result = validate(task_factory(), responses.feasible(40, 30, 5, 25))
    assert "battery_capacity_exceeded" in result.constraint_violations


def test_emissions_violation_is_reported(task_factory, responses) -> None:
    task = task_factory(emissions_limit_kg=6000.0)
    result = validate(task, responses.feasible(40, 30, 30, 0))
    assert result.allocation_valid is False
    assert "emissions_exceeded" in result.constraint_violations


def test_correct_infeasibility_with_matching_reason(task_factory, responses) -> None:
    task = task_factory(demand_mw=200.0)
    result = validate(task, responses.infeasible("insufficient_generation_capacity"))
    assert result.task_feasible is False
    assert result.reason_matches is True
    assert result.correctness is SolutionClass.CORRECT_INFEASIBILITY


def test_emissions_infeasibility_with_matching_reason(task_factory, responses) -> None:
    task = task_factory(emissions_limit_kg=1000.0)
    result = validate(task, responses.infeasible("emissions_constraint"))
    assert result.reason_matches is True
    assert result.correctness is SolutionClass.CORRECT_INFEASIBILITY


def test_infeasibility_reason_mismatch_is_not_correct(task_factory, responses) -> None:
    task = task_factory(demand_mw=200.0)
    result = validate(task, responses.infeasible("unknown"))
    assert result.reason_matches is False
    assert result.correctness is SolutionClass.INCORRECT_INFEASIBILITY


def test_false_infeasibility_claim_on_feasible_task(task_factory, responses) -> None:
    result = validate(task_factory(), responses.infeasible("no_feasible_dispatch"))
    assert result.correctness is SolutionClass.INCORRECT_INFEASIBILITY
    assert "false_infeasible_claim" in result.error_categories


def test_false_feasible_claim_on_infeasible_task(task_factory, responses) -> None:
    result = validate(task_factory(demand_mw=200.0), responses.feasible(40, 30, 50, 20))
    assert result.task_feasible is False
    assert result.correctness is SolutionClass.INCORRECT_FEASIBILITY
    assert "false_feasible_claim" in result.error_categories


@pytest.mark.parametrize(
    "raw,error",
    [
        ("not json", "invalid_json"),
        ('{"feasible": true, "reason": null}', "missing_field"),
        (
            '{"feasible": false, "reason": "unknown", "allocation": null, "extra": 1}',
            "extra_field",
        ),
        ('{"feasible": 1, "reason": null, "allocation": null}', "wrong_type"),
        (
            (
                '{"feasible": true, "reason": null, "allocation": {"solar_mw": NaN, '
                '"wind_mw": 1, "conventional_mw": 1, "battery_mw": 1}}'
            ),
            "non_finite",
        ),
        (
            (
                '{"feasible": true, "reason": null, "allocation": {"solar_mw": Infinity, '
                '"wind_mw": 1, "conventional_mw": 1, "battery_mw": 1}}'
            ),
            "non_finite",
        ),
        (
            (
                '{"feasible": true, "reason": null, "allocation": {"solar_mw": "40", '
                '"wind_mw": 1, "conventional_mw": 1, "battery_mw": 1}}'
            ),
            "wrong_type",
        ),
        (
            '{"feasible": false, "reason": null, "allocation": null}',
            "invalid_reason",
        ),
        (
            '{"feasible": true, "reason": "unknown", "allocation": null}',
            "inconsistent_schema",
        ),
    ],
)
def test_malformed_responses_are_classified(task_factory, raw: str, error: str) -> None:
    result = validate(task_factory(), raw)
    assert result.correctness is SolutionClass.MALFORMED
    assert result.schema_ok is False
    assert error in result.error_categories


def test_multiple_json_objects_are_rejected(task_factory) -> None:
    raw = '{"feasible": false, "reason": "unknown", "allocation": null} ' * 2
    result = validate(task_factory(), raw)
    assert result.schema_ok is False
    assert "invalid_json" in result.error_categories


def test_fenced_json_is_accepted_but_not_clean(task_factory) -> None:
    raw = "```json\n" + '{"feasible": false, "reason": "unknown", "allocation": null}' + "\n```"
    result = validate(task_factory(), raw)
    assert result.schema_ok is True
    assert result.text_is_clean is False


def test_duplicate_json_keys_are_rejected(task_factory) -> None:
    raw = '{"feasible": false, "feasible": true, "reason": null, "allocation": null}'
    result = validate(task_factory(), raw)
    assert result.schema_ok is False
    assert "invalid_json" in result.error_categories


def test_surrounding_prose_is_accepted_but_not_clean(task_factory, responses) -> None:
    raw = "Here is the dispatch: " + responses.feasible(40, 30, 10, 20)
    result = validate(task_factory(), raw)
    assert result.schema_ok is True
    assert result.text_is_clean is False


def test_independent_feasibility_uses_greedy_emissions(task_factory) -> None:
    task = task_factory(emissions_limit_kg=1000.0)
    feasibility = independent_feasibility(task)
    assert feasibility.feasible is False
    assert feasibility.reason == "emissions_constraint"
    assert feasibility.minimum_emissions_kg == pytest.approx(5370.0)


def test_allocation_check_reports_cost_for_invalid_allocation(task_factory, responses) -> None:
    result = validate(task_factory(), responses.feasible(50, 30, 20, 0))
    assert result.total_cost == pytest.approx(1290.0)
    assert isinstance(result.predicted_allocation, Allocation)
