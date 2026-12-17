"""Shared fixtures for the PostRL test suite."""

from __future__ import annotations

import json
from typing import Any

import pytest

from gridrl.environment.schema import EnergyTask

BASE_TASK: dict[str, Any] = {
    "task_id": "base",
    "demand_mw": 100.0,
    "solar_capacity_mw": 40.0,
    "wind_capacity_mw": 30.0,
    "conventional_capacity_mw": 50.0,
    "battery_capacity_mw": 20.0,
    "solar_cost_per_mwh": 5.0,
    "wind_cost_per_mwh": 8.0,
    "conventional_cost_per_mwh": 40.0,
    "battery_cost_per_mwh": 15.0,
    "solar_emissions_kg_per_mwh": 2.0,
    "wind_emissions_kg_per_mwh": 3.0,
    "conventional_emissions_kg_per_mwh": 500.0,
    "battery_emissions_kg_per_mwh": 10.0,
    "emissions_limit_kg": None,
    "split": "test",
    "family": "in_distribution",
    "seed": 0,
}


@pytest.fixture
def task_factory():
    def make(**overrides: Any) -> EnergyTask:
        data = dict(BASE_TASK)
        data.update(overrides)
        return EnergyTask(**data)

    return make


class Responses:
    """Builders for raw model responses used across tests."""

    @staticmethod
    def feasible(
        solar: float,
        wind: float,
        conventional: float,
        battery: float,
        *,
        extra: dict[str, Any] | None = None,
    ) -> str:
        allocation = {
            "solar_mw": solar,
            "wind_mw": wind,
            "conventional_mw": conventional,
            "battery_mw": battery,
        }
        payload: dict[str, Any] = {
            "feasible": True,
            "reason": None,
            "allocation": allocation,
        }
        if extra:
            payload.update(extra)
        return json.dumps(payload)

    @staticmethod
    def infeasible(reason: str = "insufficient_generation_capacity") -> str:
        return json.dumps({"feasible": False, "reason": reason, "allocation": None})

    @staticmethod
    def from_allocation(allocation: Any) -> str:
        values = allocation.by_source()
        return Responses.feasible(
            values["solar"],
            values["wind"],
            values["conventional"],
            values["battery"],
        )


@pytest.fixture
def responses() -> type[Responses]:
    return Responses
