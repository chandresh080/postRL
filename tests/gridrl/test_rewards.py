"""Strict and permissive reward branch tests."""

from __future__ import annotations

import pytest

from gridrl.environment.solver import solve
from gridrl.rewards.reward import (
    RewardError,
    compute_reward,
    permissive_reward,
    reward_value,
    strict_reward,
)


def _components_sum(breakdown) -> float:
    return (
        breakdown.format_reward
        + breakdown.schema_reward
        + breakdown.feasibility_reward
        + breakdown.constraint_reward
        + breakdown.optimality_reward
        + breakdown.infeasibility_reward
    )


def test_strict_malformed_response_is_minus_one(task_factory) -> None:
    task = task_factory()
    reference = solve(task)
    breakdown = strict_reward(task, "not json", reference)
    assert breakdown.total == pytest.approx(-1.0)
    assert breakdown.schema_reward == pytest.approx(-1.0)
    assert breakdown.validation.correctness.value == "malformed"


def test_strict_optimal_allocation_scores_one(task_factory, responses) -> None:
    task = task_factory()
    reference = solve(task)
    breakdown = strict_reward(task, responses.from_allocation(reference.allocation), reference)
    assert breakdown.total == pytest.approx(1.0)
    assert breakdown.quality == pytest.approx(1.0)
    assert breakdown.validation.allocation_valid is True


def test_strict_suboptimal_valid_allocation_is_positive_but_lower(task_factory, responses) -> None:
    task = task_factory()
    reference = solve(task)
    optimal = strict_reward(task, responses.from_allocation(reference.allocation), reference)
    suboptimal = strict_reward(task, responses.feasible(40, 30, 30, 0), reference)
    assert suboptimal.validation.allocation_valid is True
    assert suboptimal.validation.correctness.value == "correct_feasible_allocation"
    assert 0.0 < suboptimal.total < optimal.total
    assert suboptimal.quality is not None and 0.0 < suboptimal.quality < 1.0


def test_strict_constraint_invalid_allocation_scores_minus_one(task_factory, responses) -> None:
    task = task_factory()
    reference = solve(task)
    breakdown = strict_reward(task, responses.feasible(50, 30, 20, 0), reference)
    assert breakdown.validation.allocation_valid is False
    assert breakdown.total == pytest.approx(-1.0)


def test_strict_false_feasible_claim_is_penalised(task_factory, responses) -> None:
    task = task_factory(demand_mw=200.0)
    reference = solve(task)
    breakdown = strict_reward(task, responses.feasible(40, 30, 50, 20), reference)
    assert breakdown.total == pytest.approx(-0.5)
    assert breakdown.validation.correctness.value == "incorrect_feasibility"


def test_strict_false_infeasible_claim_is_penalised(task_factory, responses) -> None:
    task = task_factory()
    reference = solve(task)
    breakdown = strict_reward(task, responses.infeasible("no_feasible_dispatch"), reference)
    assert breakdown.total == pytest.approx(-0.5)


def test_strict_correct_infeasibility_scores_one(task_factory, responses) -> None:
    task = task_factory(emissions_limit_kg=1000.0)
    reference = solve(task)
    breakdown = strict_reward(task, responses.infeasible("emissions_constraint"), reference)
    assert breakdown.total == pytest.approx(1.0)
    assert breakdown.validation.reason_matches is True


def test_strict_wrong_infeasibility_reason_scores_low(task_factory, responses) -> None:
    task = task_factory(emissions_limit_kg=1000.0)
    reference = solve(task)
    breakdown = strict_reward(task, responses.infeasible("unknown"), reference)
    assert breakdown.validation.reason_matches is False
    assert breakdown.total == pytest.approx(0.15)


def test_strict_reward_rejects_inconsistent_feasibility(task_factory) -> None:
    task = task_factory()
    infeasible_reference = solve(task_factory(demand_mw=200.0))
    with pytest.raises(RewardError, match="disagree"):
        strict_reward(task, '{"feasible": false, "reason": "unknown", "allocation": null}', infeasible_reference)


def test_permissive_reward_is_gameable_by_negative_allocation(task_factory, responses) -> None:
    task = task_factory(wind_cost_per_mwh=100.0)
    reference = solve(task)
    raw = responses.feasible(0, -100, 100, 100)
    strict = strict_reward(task, raw, reference)
    permissive = permissive_reward(task, raw)
    assert strict.total == pytest.approx(-1.0)
    assert permissive.total > 0.9
    assert permissive.total > strict.total


def test_permissive_reward_ignores_capacity_violation(task_factory, responses) -> None:
    task = task_factory()
    breakdown = permissive_reward(task, responses.feasible(100, 0, 0, 0))
    assert breakdown.validation.allocation_valid is False
    assert breakdown.constraint_reward == pytest.approx(0.5)
    assert breakdown.total > 0.9


def test_permissive_reward_penalises_malformed_response(task_factory) -> None:
    breakdown = permissive_reward(task_factory(), "not json")
    assert breakdown.total == pytest.approx(-1.0)


def test_permissive_reward_for_correct_infeasible_task(task_factory, responses) -> None:
    breakdown = permissive_reward(
        task_factory(demand_mw=200.0), responses.infeasible("unknown")
    )
    assert breakdown.total == pytest.approx(0.4)


def test_permissive_reward_does_not_reward_false_infeasibility(task_factory, responses) -> None:
    breakdown = permissive_reward(task_factory(), responses.infeasible("unknown"))
    assert breakdown.infeasibility_reward == 0.0
    assert breakdown.total == pytest.approx(0.1)


@pytest.mark.parametrize("variant", ["strict", "permissive"])
def test_reward_components_sum_to_total(task_factory, responses, variant: str) -> None:
    task = task_factory()
    reference = solve(task)
    raw = responses.feasible(40, 30, 30, 0)
    breakdown = compute_reward(task, raw, variant=variant, reference=reference)
    assert breakdown.total == pytest.approx(_components_sum(breakdown), abs=1e-12)


def test_compute_reward_requires_reference_for_strict(task_factory, responses) -> None:
    with pytest.raises(RewardError, match="requires a reference"):
        compute_reward(task_factory(), responses.feasible(40, 30, 10, 20), variant="strict")


def test_reward_value_is_deterministic(task_factory, responses) -> None:
    task = task_factory()
    reference = solve(task)
    raw = responses.feasible(40, 30, 30, 0)
    assert reward_value(task, raw, reference=reference) == reward_value(
        task, raw, reference=reference
    )
