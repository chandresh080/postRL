"""Configuration for deterministic PostRL dataset generation."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

FAMILY_ORDER: tuple[str, ...] = (
    "feasible",
    "boundary",
    "zero_demand",
    "zero_capacity",
    "infeasible_capacity",
    "infeasible_emissions",
)

FEASIBLE_FAMILIES: frozenset[str] = frozenset(
    {"feasible", "boundary", "zero_demand", "zero_capacity"}
)
INFEASIBLE_FAMILIES: frozenset[str] = frozenset(
    {"infeasible_capacity", "infeasible_emissions"}
)


class ConfigError(ValueError):
    """Raised when a generator configuration is malformed."""


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise ConfigError(f"{name} must be finite")
    return result


@dataclass(frozen=True)
class RangeSpec:
    low: float
    high: float

    def __post_init__(self) -> None:
        if self.low > self.high:
            raise ConfigError(f"range low {self.low} exceeds high {self.high}")

    def to_dict(self) -> dict[str, float]:
        return {"low": self.low, "high": self.high}

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any], name: str) -> RangeSpec:
        if not isinstance(data, Mapping) or set(data) != {"low", "high"}:
            raise ConfigError(f"{name} must contain exactly 'low' and 'high'")
        return cls(low=_finite_number(data["low"], f"{name}.low"), high=_finite_number(data["high"], f"{name}.high"))


@dataclass(frozen=True)
class DistributionSpec:
    demand: RangeSpec
    solar_capacity: RangeSpec
    wind_capacity: RangeSpec
    conventional_capacity: RangeSpec
    battery_capacity: RangeSpec
    solar_cost: RangeSpec
    wind_cost: RangeSpec
    conventional_cost: RangeSpec
    battery_cost: RangeSpec
    solar_emissions: RangeSpec
    wind_emissions: RangeSpec
    conventional_emissions: RangeSpec
    battery_emissions: RangeSpec
    emissions_limit_probability: float
    emissions_slack: RangeSpec

    _RANGE_FIELDS = (
        "demand",
        "solar_capacity",
        "wind_capacity",
        "conventional_capacity",
        "battery_capacity",
        "solar_cost",
        "wind_cost",
        "conventional_cost",
        "battery_cost",
        "solar_emissions",
        "wind_emissions",
        "conventional_emissions",
        "battery_emissions",
        "emissions_slack",
    )

    def __post_init__(self) -> None:
        if not 0.0 <= self.emissions_limit_probability <= 1.0:
            raise ConfigError("emissions_limit_probability must lie in [0, 1]")
        if self.emissions_slack.low < 0.0:
            raise ConfigError("emissions_slack must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for field_name in self._RANGE_FIELDS:
            result[field_name] = getattr(self, field_name).to_dict()
        result["emissions_limit_probability"] = self.emissions_limit_probability
        return result

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any], name: str) -> DistributionSpec:
        expected = set(cls._RANGE_FIELDS) | {"emissions_limit_probability"}
        if not isinstance(data, Mapping) or set(data) != expected:
            missing = sorted(expected - set(data))
            extra = sorted(set(data) - expected)
            raise ConfigError(f"{name} keys mismatch: missing={missing}, extra={extra}")
        ranges = {
            field_name: RangeSpec.from_mapping(data[field_name], f"{name}.{field_name}")
            for field_name in cls._RANGE_FIELDS
        }
        return cls(
            **ranges,
            emissions_limit_probability=_finite_number(
                data["emissions_limit_probability"],
                f"{name}.emissions_limit_probability",
            ),
        )


@dataclass(frozen=True)
class SplitSpec:
    size: int
    distribution: str

    def __post_init__(self) -> None:
        if not isinstance(self.size, int) or isinstance(self.size, bool) or self.size < 0:
            raise ConfigError("split size must be a non-negative integer")
        if not isinstance(self.distribution, str) or not self.distribution:
            raise ConfigError("split distribution must be a non-empty string")

    def to_dict(self) -> dict[str, Any]:
        return {"size": self.size, "distribution": self.distribution}


@dataclass(frozen=True)
class GeneratorConfig:
    version: str
    seed: int
    tolerance: float
    splits: Mapping[str, SplitSpec]
    family_mix: Mapping[str, float]
    distributions: Mapping[str, DistributionSpec]
    split_family_mix: Mapping[str, Mapping[str, float]] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.version, str) or not self.version:
            raise ConfigError("version must be a non-empty string")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool) or self.seed < 0:
            raise ConfigError("seed must be a non-negative integer")
        if not math.isfinite(self.tolerance) or self.tolerance <= 0.0:
            raise ConfigError("tolerance must be positive and finite")
        if not self.splits:
            raise ConfigError("at least one split is required")

        unknown_families = sorted(set(self.family_mix) - set(FAMILY_ORDER))
        if unknown_families:
            raise ConfigError(f"unknown family names: {unknown_families}")
        total = sum(self.family_mix.values())
        if abs(total - 1.0) > 1e-6:
            raise ConfigError(f"family_mix must sum to 1.0, got {total}")
        if any(weight < 0.0 for weight in self.family_mix.values()):
            raise ConfigError("family weights must be non-negative")

        for split_name, split in self.splits.items():
            if split.distribution not in self.distributions:
                raise ConfigError(
                    f"split {split_name!r} references unknown distribution {split.distribution!r}"
                )

        for split_name, mix in (self.split_family_mix or {}).items():
            if split_name not in self.splits:
                raise ConfigError(f"split_family_mix references unknown split {split_name!r}")
            unknown = sorted(set(mix) - set(FAMILY_ORDER))
            if unknown:
                raise ConfigError(f"unknown family names for split {split_name!r}: {unknown}")
            mix_total = sum(mix.values())
            if abs(mix_total - 1.0) > 1e-6:
                raise ConfigError(
                    f"split_family_mix[{split_name!r}] must sum to 1.0, got {mix_total}"
                )
            if any(weight < 0.0 for weight in mix.values()):
                raise ConfigError(
                    f"split_family_mix[{split_name!r}] weights must be non-negative"
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "seed": self.seed,
            "tolerance": self.tolerance,
            "splits": {name: split.to_dict() for name, split in self.splits.items()},
            "family_mix": dict(self.family_mix),
            "split_family_mix": {
                name: dict(mix) for name, mix in (self.split_family_mix or {}).items()
            },
            "distributions": {
                name: distribution.to_dict()
                for name, distribution in self.distributions.items()
            },
        }


    def family_mix_for_split(self, split_name: str) -> dict[str, float]:
        """Return the explicit family mix for a split, or the global default."""
        if split_name not in self.splits:
            raise ConfigError(f"unknown split {split_name!r}")
        selected = (self.split_family_mix or {}).get(split_name, self.family_mix)
        return dict(selected)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> GeneratorConfig:
        if not isinstance(data, Mapping) or "generator" not in data:
            raise ConfigError("config must contain a top-level 'generator' mapping")
        generator = data["generator"]
        if not isinstance(generator, Mapping):
            raise ConfigError("'generator' must be a mapping")

        expected = {"version", "seed", "tolerance", "splits", "family_mix", "distributions"}
        optional = {"split_family_mix"}
        missing = sorted(expected - set(generator))
        extra = sorted(set(generator) - expected - optional)
        if missing or extra:
            raise ConfigError(f"generator keys mismatch: missing={missing}, extra={extra}")

        raw_splits = generator["splits"]
        if not isinstance(raw_splits, Mapping) or not raw_splits:
            raise ConfigError("splits must be a non-empty mapping")
        splits = {}
        for name, value in raw_splits.items():
            if not isinstance(value, Mapping) or set(value) != {"size", "distribution"}:
                raise ConfigError(f"split {name!r} must contain size and distribution")
            splits[str(name)] = SplitSpec(
                size=value["size"],
                distribution=str(value["distribution"]),
            )

        raw_mix = generator["family_mix"]
        if not isinstance(raw_mix, Mapping):
            raise ConfigError("family_mix must be a mapping")
        family_mix = {
            str(name): _finite_number(weight, f"family_mix.{name}")
            for name, weight in raw_mix.items()
        }

        raw_split_mix = generator.get("split_family_mix", {})
        if not isinstance(raw_split_mix, Mapping):
            raise ConfigError("split_family_mix must be a mapping")
        split_family_mix: dict[str, dict[str, float]] = {}
        for split_name, raw_mix_for_split in raw_split_mix.items():
            if not isinstance(raw_mix_for_split, Mapping):
                raise ConfigError(f"split_family_mix.{split_name} must be a mapping")
            split_family_mix[str(split_name)] = {
                str(name): _finite_number(weight, f"split_family_mix.{split_name}.{name}")
                for name, weight in raw_mix_for_split.items()
            }

        raw_distributions = generator["distributions"]
        if not isinstance(raw_distributions, Mapping) or not raw_distributions:
            raise ConfigError("distributions must be a non-empty mapping")
        distributions = {
            str(name): DistributionSpec.from_mapping(value, f"distributions.{name}")
            for name, value in raw_distributions.items()
        }

        return cls(
            version=str(generator["version"]),
            seed=generator["seed"],
            tolerance=_finite_number(generator["tolerance"], "tolerance"),
            splits=splits,
            family_mix=family_mix,
            distributions=distributions,
            split_family_mix=split_family_mix or None,
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> GeneratorConfig:
        with open(path, "r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
        return cls.from_mapping(data)
