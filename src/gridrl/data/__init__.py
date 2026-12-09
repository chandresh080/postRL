"""Deterministic dataset generation, serialisation and leakage auditing."""

from .dataset import (
    DatasetRecord,
    build_target,
    read_jsonl,
    render_prompt,
    write_jsonl,
    write_metadata,
)
from .generate import DatasetBundle, GenerationError, generate_dataset
from .leakage import LeakageReport, check_leakage, configuration_signature

__all__ = [
    "DatasetBundle",
    "DatasetRecord",
    "GenerationError",
    "LeakageReport",
    "build_target",
    "check_leakage",
    "configuration_signature",
    "generate_dataset",
    "read_jsonl",
    "render_prompt",
    "write_jsonl",
    "write_metadata",
]
