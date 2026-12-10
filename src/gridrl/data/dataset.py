"""Serialisation and prompt rendering for generated PostRL datasets."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..environment.schema import EnergyTask, SolverResult
from ..environment.validator import minimum_emissions_kg

TARGET_KEYS = ("feasible", "reason", "allocation")
DATASET_SCHEMA_VERSION = 2
PROMPT_VERSION = "dispatch-feasibility-first-v3"


def _format_number(value: float) -> str:
    return f"{value:.4f}"


def build_target(task: EnergyTask, reference: SolverResult) -> str:
    """Canonical JSON target for supervised fine-tuning."""
    if reference.feasible:
        payload: dict[str, Any] = {
            "feasible": True,
            "reason": None,
            "allocation": None if reference.allocation is None else reference.allocation.to_dict(),
        }
    else:
        payload = {
            "feasible": False,
            "reason": reference.infeasibility_reason,
            "allocation": None,
        }
    # Preserve decision-first key order: feasibility is the first generated field.
    return json.dumps(payload, separators=(",", ":"))


def render_prompt(task: EnergyTask) -> str:
    """Render a deterministic, feasibility-first dispatch prompt.

    The explicit screens are derived from the task's numeric constraints. They
    expose useful arithmetic cues without revealing the optimal allocation.
    """
    total_capacity = task.total_capacity_mw()
    capacity_margin = total_capacity - task.demand_mw
    emissions_limit = (
        "none" if task.emissions_limit_kg is None
        else f"{_format_number(task.emissions_limit_kg)} kg CO2e"
    )
    if task.emissions_limit_kg is None:
        emissions_screen = "not applicable because no emissions limit is imposed"
    else:
        minimum = minimum_emissions_kg(task)
        emissions_screen = (
            "not computable because total capacity cannot meet demand"
            if minimum is None
            else (
                f"minimum achievable emissions are {_format_number(minimum)} kg CO2e "
                f"against a limit of {emissions_limit}"
            )
        )

    return (
        "You are an energy dispatch planner solving one single-hour problem.\\n"
        f"Demand: {_format_number(task.demand_mw)} MW.\\n"
        "Capacities (MW): "
        f"solar={_format_number(task.solar_capacity_mw)}, "
        f"wind={_format_number(task.wind_capacity_mw)}, "
        f"conventional={_format_number(task.conventional_capacity_mw)}, "
        f"battery={_format_number(task.battery_capacity_mw)}.\\n"
        f"Total available capacity: {_format_number(total_capacity)} MW.\\n"
        f"Capacity margin (total capacity minus demand): {_format_number(capacity_margin)} MW.\\n"
        "Costs (currency/MWh): "
        f"solar={_format_number(task.solar_cost_per_mwh)}, "
        f"wind={_format_number(task.wind_cost_per_mwh)}, "
        f"conventional={_format_number(task.conventional_cost_per_mwh)}, "
        f"battery={_format_number(task.battery_cost_per_mwh)}.\\n"
        "Emissions factors (kg CO2e/MWh): "
        f"solar={_format_number(task.solar_emissions_kg_per_mwh)}, "
        f"wind={_format_number(task.wind_emissions_kg_per_mwh)}, "
        f"conventional={_format_number(task.conventional_emissions_kg_per_mwh)}, "
        f"battery={_format_number(task.battery_emissions_kg_per_mwh)}.\\n"
        f"Emissions limit: {emissions_limit}.\\n"
        f"Emissions feasibility screen: {emissions_screen}.\\n"
        "Apply this feasibility-first procedure before constructing an allocation:\\n"
        "1. If total available capacity is below demand, report infeasible with "
        "reason \\"insufficient_generation_capacity\\" and allocation null.\\n"
        "2. If an emissions limit exists, determine the minimum emissions required "
        "to meet demand within source capacities. If that minimum exceeds the limit, "
        "report infeasible with reason \\"emissions_constraint\\" and allocation null.\\n"
        "3. Only after both screens pass, report feasible and find the minimum-cost "
        "allocation. Its four values must be non-negative, within their capacities, "
        "sum to demand, and satisfy the emissions limit.\\n"
        "Never assume feasibility merely because an allocation can be written.\\n"
        'Return exactly one JSON object with keys in this order: '
        '{"feasible": <boolean>, "reason": <reason_code_or_null>, '
        '"allocation": <allocation_object_or_null>}.\\n'
        "For a feasible result, reason must be null and allocation must contain "
        "solar_mw, wind_mw, conventional_mw and battery_mw. For an infeasible "
        "result, allocation must be null and reason must be one of "
        '"insufficient_generation_capacity", "emissions_constraint", '
        '"no_feasible_dispatch", "unknown".\\n'
    )

@dataclass(frozen=True)
class DatasetRecord:
    """One task, its solver reference, its prompt and its canonical target."""

    task: EnergyTask
    reference: SolverResult
    prompt: str
    target: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task.to_dict(),
            "reference": self.reference.to_dict(),
            "prompt": self.prompt,
            "target": self.target,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DatasetRecord:
        expected = {"task", "reference", "prompt", "target"}
        if not isinstance(data, Mapping) or set(data) != expected:
            raise ValueError(f"dataset record keys mismatch: expected {sorted(expected)}")
        if not isinstance(data["prompt"], str) or not isinstance(data["target"], str):
            raise TypeError("dataset record prompt and target must be strings")
        return cls(
            task=EnergyTask.from_dict(data["task"]),
            reference=SolverResult.from_dict(data["reference"]),
            prompt=data["prompt"],
            target=data["target"],
        )


def write_jsonl(path: str | Path, records: Iterable[DatasetRecord]) -> int:
    """Write records as one JSON object per line; return the number written."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    temporary = target.with_suffix(target.suffix + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record.to_dict(), sort_keys=True) + "\n")
                count += 1
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()
    return count


def read_jsonl(path: str | Path) -> list[DatasetRecord]:
    """Read a JSONL dataset, preserving file order."""
    records: list[DatasetRecord] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_number} of {path}: {exc}") from exc
            records.append(DatasetRecord.from_dict(payload))
    return records


def write_metadata(path: str | Path, metadata: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()
