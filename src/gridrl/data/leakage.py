"""Leakage and consistency audits for generated PostRL datasets."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from ..environment.parser import parse_response
from ..environment.schema import EnergyTask
from ..environment.validator import check_allocation, independent_feasibility
from .dataset import DatasetRecord


def configuration_signature(task: EnergyTask) -> tuple[Any, ...]:
    """Canonical, rounded problem configuration.

    ``task_id``, split, family and provenance fields are intentionally excluded.
    Two tasks with the same signature describe the same numerical problem.
    """
    limit = None if task.emissions_limit_kg is None else round(task.emissions_limit_kg, 6)
    return (
        round(task.demand_mw, 6),
        round(task.solar_capacity_mw, 6),
        round(task.wind_capacity_mw, 6),
        round(task.conventional_capacity_mw, 6),
        round(task.battery_capacity_mw, 6),
        round(task.solar_cost_per_mwh, 6),
        round(task.wind_cost_per_mwh, 6),
        round(task.conventional_cost_per_mwh, 6),
        round(task.battery_cost_per_mwh, 6),
        round(task.solar_emissions_kg_per_mwh, 6),
        round(task.wind_emissions_kg_per_mwh, 6),
        round(task.conventional_emissions_kg_per_mwh, 6),
        round(task.battery_emissions_kg_per_mwh, 6),
        limit,
    )


@dataclass
class LeakageReport:
    """Structured result of a dataset audit."""

    split_sizes: dict[str, int] = field(default_factory=dict)
    feasibility_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    duplicate_ids: list[str] = field(default_factory=list)
    duplicate_configurations: list[tuple[Any, ...]] = field(default_factory=list)
    cross_split_configurations: list[tuple[Any, ...]] = field(default_factory=list)
    ood_train_overlap: list[tuple[Any, ...]] = field(default_factory=list)
    missing_references: list[str] = field(default_factory=list)
    label_mismatches: list[str] = field(default_factory=list)
    invalid_references: list[str] = field(default_factory=list)
    target_mismatches: list[str] = field(default_factory=list)

    @property
    def is_clean(self) -> bool:
        return not any(
            (
                self.duplicate_ids,
                self.duplicate_configurations,
                self.cross_split_configurations,
                self.ood_train_overlap,
                self.missing_references,
                self.label_mismatches,
                self.invalid_references,
                self.target_mismatches,
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "clean": self.is_clean,
            "split_sizes": dict(self.split_sizes),
            "feasibility_counts": {
                split: dict(counts) for split, counts in self.feasibility_counts.items()
            },
            "duplicate_ids": list(self.duplicate_ids),
            "duplicate_configurations": [list(item) for item in self.duplicate_configurations],
            "cross_split_configurations": [
                list(item) for item in self.cross_split_configurations
            ],
            "ood_train_overlap": [list(item) for item in self.ood_train_overlap],
            "missing_references": list(self.missing_references),
            "label_mismatches": list(self.label_mismatches),
            "invalid_references": list(self.invalid_references),
            "target_mismatches": list(self.target_mismatches),
        }


def check_leakage(records: Iterable[DatasetRecord]) -> LeakageReport:
    """Audit IDs, configurations, solver labels, references and targets.

    The audit independently re-checks every reference allocation with the
    validator and every feasibility label with the greedy feasibility check.  It
    never trusts the stored label on its own.
    """
    records = list(records)
    report = LeakageReport()

    id_counts: Counter[str] = Counter()
    signature_counts: Counter[tuple[Any, ...]] = Counter()
    splits_by_signature: defaultdict[tuple[Any, ...], set[str]] = defaultdict(set)
    feasibility_counts: defaultdict[str, Counter[str]] = defaultdict(Counter)

    for record in records:
        task = record.task
        reference = record.reference
        id_counts[task.task_id] += 1
        signature = configuration_signature(task)
        signature_counts[signature] += 1
        splits_by_signature[signature].add(task.split)
        feasibility_counts[task.split][str(reference.feasible)] += 1
        report.split_sizes[task.split] = report.split_sizes.get(task.split, 0) + 1

        if reference.feasible:
            if reference.allocation is None or reference.objective_value is None:
                report.missing_references.append(task.task_id)
            else:
                check = check_allocation(task, reference.allocation)
                if not check.valid:
                    report.invalid_references.append(task.task_id)
        else:
            if reference.allocation is not None or reference.objective_value is not None:
                report.missing_references.append(task.task_id)
            if reference.infeasibility_reason is None:
                report.missing_references.append(task.task_id)

        feasibility = independent_feasibility(task)
        if feasibility.feasible != reference.feasible:
            report.label_mismatches.append(task.task_id)
        if task.feasibility_label is not None and (
            (task.feasibility_label == "feasible") != reference.feasible
        ):
            report.label_mismatches.append(task.task_id)
        if reference.feasible:
            if task.infeasibility_reason is not None:
                report.label_mismatches.append(task.task_id)
        elif task.infeasibility_reason != reference.infeasibility_reason:
            report.label_mismatches.append(task.task_id)

        parsed_target = parse_response(record.target)
        if not parsed_target.schema_ok or parsed_target.prediction is None or parsed_target.prediction.feasible != reference.feasible:
            report.target_mismatches.append(task.task_id)
        elif reference.feasible:
            if parsed_target.prediction.allocation != reference.allocation:
                report.target_mismatches.append(task.task_id)
        elif parsed_target.prediction.reason != reference.infeasibility_reason:
            report.target_mismatches.append(task.task_id)

    report.duplicate_ids = sorted(
        task_id for task_id, count in id_counts.items() if count > 1
    )
    report.duplicate_configurations = sorted(
        signature for signature, count in signature_counts.items() if count > 1
    )
    report.cross_split_configurations = sorted(
        signature for signature, splits in splits_by_signature.items() if len(splits) > 1
    )

    train_signatures = {
        configuration_signature(record.task)
        for record in records
        if record.task.split == "train"
    }
    ood_signatures = {
        configuration_signature(record.task)
        for record in records
        if record.task.split == "ood_test"
    }
    report.ood_train_overlap = sorted(train_signatures & ood_signatures)
    report.feasibility_counts = {
        split: dict(counts) for split, counts in feasibility_counts.items()
    }
    return report
