"""Deterministic construction of PostRL train/validation/test/OOD datasets.

Feasible tasks are feasible by construction; infeasible tasks are created by
controlled demand or emissions violations.  Every task is then solved by the
reference solver and the construction expectation is asserted, so labels are
solver-verified rather than heuristic.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from ..config import (
    FAMILY_ORDER,
    FEASIBLE_FAMILIES,
    DistributionSpec,
    GeneratorConfig,
    SplitSpec,
)
from ..environment.schema import EnergyTask, SolverResult
from ..environment.solver import solve
from ..environment.validator import (
    CAPACITY_REASON,
    EMISSIONS_REASON,
    independent_feasibility,
    minimum_emissions_kg,
)
from ..utils.reproducibility import derive_split_seed
from .dataset import (
    DATASET_SCHEMA_VERSION,
    PROMPT_VERSION,
    DatasetRecord,
    build_target,
    render_prompt,
    write_jsonl,
    write_metadata,
)

CAPACITY_FIELDS: tuple[str, ...] = (
    "solar_capacity_mw",
    "wind_capacity_mw",
    "conventional_capacity_mw",
    "battery_capacity_mw",
)
EMISSIONS_FIELDS: tuple[str, ...] = (
    "solar_emissions_kg_per_mwh",
    "wind_emissions_kg_per_mwh",
    "conventional_emissions_kg_per_mwh",
    "battery_emissions_kg_per_mwh",
)
SAMPLE_DECIMALS = 4
MAX_RESAMPLE = 250


class GenerationError(RuntimeError):
    """Raised when a constructed task does not have the expected solver verdict."""


def _round_uniform(rng: np.random.Generator, low: float, high: float) -> float:
    return round(float(rng.uniform(low, high)), SAMPLE_DECIMALS)


def _sample_base(rng: np.random.Generator, spec: DistributionSpec) -> dict[str, float]:
    return {
        "solar_capacity_mw": _round_uniform(rng, spec.solar_capacity.low, spec.solar_capacity.high),
        "wind_capacity_mw": _round_uniform(rng, spec.wind_capacity.low, spec.wind_capacity.high),
        "conventional_capacity_mw": _round_uniform(
            rng, spec.conventional_capacity.low, spec.conventional_capacity.high
        ),
        "battery_capacity_mw": _round_uniform(
            rng, spec.battery_capacity.low, spec.battery_capacity.high
        ),
        "solar_cost_per_mwh": _round_uniform(rng, spec.solar_cost.low, spec.solar_cost.high),
        "wind_cost_per_mwh": _round_uniform(rng, spec.wind_cost.low, spec.wind_cost.high),
        "conventional_cost_per_mwh": _round_uniform(
            rng, spec.conventional_cost.low, spec.conventional_cost.high
        ),
        "battery_cost_per_mwh": _round_uniform(
            rng, spec.battery_cost.low, spec.battery_cost.high
        ),
        "solar_emissions_kg_per_mwh": _round_uniform(
            rng, spec.solar_emissions.low, spec.solar_emissions.high
        ),
        "wind_emissions_kg_per_mwh": _round_uniform(
            rng, spec.wind_emissions.low, spec.wind_emissions.high
        ),
        "conventional_emissions_kg_per_mwh": _round_uniform(
            rng, spec.conventional_emissions.low, spec.conventional_emissions.high
        ),
        "battery_emissions_kg_per_mwh": _round_uniform(
            rng, spec.battery_emissions.low, spec.battery_emissions.high
        ),
    }


def _capacity_total(base: dict[str, float]) -> float:
    return sum(base[field] for field in CAPACITY_FIELDS)


def _sample_capacity_base(
    rng: np.random.Generator,
    spec: DistributionSpec,
    *,
    min_total: float,
    zero_fields: tuple[str, ...] = (),
) -> dict[str, float]:
    for _ in range(MAX_RESAMPLE):
        base = _sample_base(rng, spec)
        for field in zero_fields:
            base[field] = 0.0
        if _capacity_total(base) >= min_total:
            return base
    raise GenerationError(
        f"could not sample capacities with total >= {min_total}; "
        "check the configured capacity ranges"
    )


def _sample_feasible_demand(
    rng: np.random.Generator,
    spec: DistributionSpec,
    total_capacity: float,
) -> float | None:
    upper = min(spec.demand.high, 0.9 * total_capacity)
    if upper < spec.demand.low:
        return None
    return _round_uniform(rng, spec.demand.low, upper)


def _make_task(
    *,
    task_id: str,
    split: str,
    family: str,
    seed: int,
    demand: float,
    base: dict[str, float],
    emissions_limit: float | None,
) -> EnergyTask:
    return EnergyTask(
        task_id=task_id,
        demand_mw=demand,
        emissions_limit_kg=emissions_limit,
        split=split,
        family=family,
        seed=seed,
        **base,
    )


def _feasible_limit(rng: np.random.Generator, spec: DistributionSpec, task: EnergyTask) -> float | None:
    if rng.random() >= spec.emissions_limit_probability:
        return None
    minimum = minimum_emissions_kg(task)
    if minimum is None:
        raise GenerationError("task unexpectedly has insufficient capacity")
    slack = float(rng.uniform(spec.emissions_slack.low, spec.emissions_slack.high))
    # Ceil so rounding to four decimals cannot make a feasible limit tighter
    # than the true minimum emissions.
    return math.ceil(minimum * slack * 10**SAMPLE_DECIMALS) / 10**SAMPLE_DECIMALS


def _generate_feasible(
    rng: np.random.Generator,
    spec: DistributionSpec,
    family: str,
    task_id: str,
    split: str,
    seed: int,
) -> EnergyTask:
    zero_fields: tuple[str, ...] = ()
    if family == "zero_capacity":
        zero_fields = ("solar_capacity_mw", "battery_capacity_mw")

    if family == "zero_demand":
        base = _sample_capacity_base(rng, spec, min_total=0.0, zero_fields=zero_fields)
        task = _make_task(
            task_id=task_id,
            split=split,
            family=family,
            seed=seed,
            demand=0.0,
            base=base,
            emissions_limit=None,
        )
        return replace(task, emissions_limit_kg=_feasible_limit(rng, spec, task))

    min_total = spec.demand.low / 0.9
    for _ in range(MAX_RESAMPLE):
        base = _sample_capacity_base(rng, spec, min_total=min_total, zero_fields=zero_fields)
        total = _capacity_total(base)
        if family == "boundary":
            demand = round(total, SAMPLE_DECIMALS)
        else:
            sampled = _sample_feasible_demand(rng, spec, total)
            if sampled is None:
                continue
            demand = sampled
        task = _make_task(
            task_id=task_id,
            split=split,
            family=family,
            seed=seed,
            demand=demand,
            base=base,
            emissions_limit=None,
        )
        return replace(task, emissions_limit_kg=_feasible_limit(rng, spec, task))
    raise GenerationError(f"could not construct a feasible {family} task")


def _generate_infeasible_capacity(
    rng: np.random.Generator,
    spec: DistributionSpec,
    task_id: str,
    split: str,
    seed: int,
) -> EnergyTask:
    base = _sample_base(rng, spec)
    total = _capacity_total(base)
    demand = round(total + max(1.0, total * float(rng.uniform(0.05, 0.4))), SAMPLE_DECIMALS)
    return _make_task(
        task_id=task_id,
        split=split,
        family="infeasible_capacity",
        seed=seed,
        demand=demand,
        base=base,
        emissions_limit=None,
    )


def _generate_infeasible_emissions(
    rng: np.random.Generator,
    spec: DistributionSpec,
    task_id: str,
    split: str,
    seed: int,
) -> EnergyTask:
    min_total = spec.demand.low / 0.9
    for _ in range(MAX_RESAMPLE):
        base = _sample_base(rng, spec)
        for field in EMISSIONS_FIELDS:
            base[field] = max(base[field], 0.1)
        total = _capacity_total(base)
        if total < min_total:
            continue
        demand = _sample_feasible_demand(rng, spec, total)
        if demand is None or demand <= 0.0:
            continue
        task = _make_task(
            task_id=task_id,
            split=split,
            family="infeasible_emissions",
            seed=seed,
            demand=demand,
            base=base,
            emissions_limit=None,
        )
        minimum = minimum_emissions_kg(task)
        if minimum is None or minimum <= 0.0:
            continue
        factor = float(rng.uniform(0.2, 0.9))
        limit = math.floor(minimum * factor * 10**SAMPLE_DECIMALS) / 10**SAMPLE_DECIMALS
        if limit >= minimum:
            limit = max(0.0, minimum - 10 ** (-SAMPLE_DECIMALS))
        return replace(task, emissions_limit_kg=limit)
    raise GenerationError("could not construct an emissions-infeasible task")


def _verify_construction(family: str, task: EnergyTask, reference: SolverResult) -> None:
    feasibility = independent_feasibility(task)
    if feasibility.feasible != reference.feasible:
        raise GenerationError(
            f"{task.task_id}: solver/validator feasibility disagreement "
            f"(solver={reference.feasible}, validator={feasibility.feasible})"
        )
    if family in FEASIBLE_FAMILIES and not reference.feasible:
        raise GenerationError(f"{task.task_id}: constructed feasible task solved as infeasible")
    if family == "infeasible_capacity" and (
        reference.feasible or reference.infeasibility_reason != CAPACITY_REASON
    ):
        raise GenerationError(
            f"{task.task_id}: expected {CAPACITY_REASON}, got "
            f"{reference.infeasibility_reason!r}"
        )
    if family == "infeasible_emissions" and (
        reference.feasible or reference.infeasibility_reason != EMISSIONS_REASON
    ):
        raise GenerationError(
            f"{task.task_id}: expected {EMISSIONS_REASON}, got "
            f"{reference.infeasibility_reason!r}"
        )


def _allocate_counts(size: int, mix: dict[str, float]) -> dict[str, int]:
    raw = {family: size * weight for family, weight in mix.items()}
    counts = {family: math.floor(value) for family, value in raw.items()}
    remainder = size - sum(counts.values())
    order = {family: index for index, family in enumerate(FAMILY_ORDER)}
    ranked = sorted(
        raw,
        key=lambda family: (-(raw[family] - counts[family]), order.get(family, len(order))),
    )
    for family in ranked[:remainder]:
        counts[family] += 1
    return counts


def _generate_split(
    config: GeneratorConfig,
    split_name: str,
    split: SplitSpec,
) -> tuple[DatasetRecord, ...]:
    rng = np.random.default_rng(derive_split_seed(config.seed, split_name))
    spec = config.distributions[split.distribution]
    counts = _allocate_counts(split.size, config.family_mix_for_split(split_name))
    records: list[DatasetRecord] = []

    for family in FAMILY_ORDER:
        for index in range(counts.get(family, 0)):
            task_id = f"{split_name}-{family}-{index:05d}"
            seed = int(rng.integers(0, 2**31 - 1))
            if family in FEASIBLE_FAMILIES:
                task = _generate_feasible(rng, spec, family, task_id, split_name, seed)
            elif family == "infeasible_capacity":
                task = _generate_infeasible_capacity(rng, spec, task_id, split_name, seed)
            elif family == "infeasible_emissions":
                task = _generate_infeasible_emissions(rng, spec, task_id, split_name, seed)
            else:  # pragma: no cover - guarded by config validation
                raise GenerationError(f"unknown family {family!r}")

            reference = solve(task, config.tolerance)
            _verify_construction(family, task, reference)
            labelled = replace(
                task,
                feasibility_label="feasible" if reference.feasible else "infeasible",
                infeasibility_reason=reference.infeasibility_reason,
            )
            records.append(
                DatasetRecord(
                    task=labelled,
                    reference=reference,
                    prompt=render_prompt(labelled),
                    target=build_target(labelled, reference),
                )
            )
    return tuple(records)


@dataclass(frozen=True)
class DatasetBundle:
    """All generated splits plus generator metadata."""

    config: GeneratorConfig
    splits: dict[str, tuple[DatasetRecord, ...]]
    metadata: dict[str, Any]

    @property
    def records(self) -> tuple[DatasetRecord, ...]:
        return tuple(record for split in self.splits.values() for record in split)

    def write(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        split_files: dict[str, dict[str, Any]] = {}
        for split_name, records in self.splits.items():
            path = directory / f"{split_name}.jsonl"
            count = write_jsonl(path, records)
            split_files[split_name] = {
                "path": path.name,
                "count": count,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        metadata = dict(self.metadata)
        config_payload = json.dumps(
            self.config.to_dict(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        metadata["manifest"] = {
            "schema_version": DATASET_SCHEMA_VERSION,
            "prompt_version": PROMPT_VERSION,
            "config_sha256": hashlib.sha256(config_payload).hexdigest(),
            "split_files": split_files,
        }
        write_metadata(directory / "dataset_meta.json", metadata)


def _metadata(config: GeneratorConfig, splits: dict[str, tuple[DatasetRecord, ...]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for split_name, records in splits.items():
        families: dict[str, int] = {}
        feasible = 0
        for record in records:
            families[record.task.family] = families.get(record.task.family, 0) + 1
            feasible += int(record.reference.feasible)
        summary[split_name] = {
            "size": len(records),
            "feasible": feasible,
            "infeasible": len(records) - feasible,
            "families": dict(sorted(families.items())),
        }
    return {
        "generator_version": config.version,
        "seed": config.seed,
        "tolerance": config.tolerance,
        "config": config.to_dict(),
        "splits": summary,
    }


def generate_dataset(config: GeneratorConfig) -> DatasetBundle:
    """Generate every configured split deterministically."""
    splits = {
        name: _generate_split(config, name, spec)
        for name, spec in config.splits.items()
    }
    return DatasetBundle(config=config, splits=splits, metadata=_metadata(config, splits))
