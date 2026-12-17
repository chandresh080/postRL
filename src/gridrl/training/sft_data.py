"""Chat-template formatting and completion-only loss masking for PostRL SFT.

Only assistant completion tokens are supervised.  Every system, user, chat-template
and padding token receives label ``-100``.  Overlong examples are reported and
filtered; valid JSON targets are never silently truncated.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..data.dataset import PROMPT_VERSION, build_target, render_prompt
from ..environment.parser import parse_response
from ..environment.schema import DEFAULT_TOLERANCE, EnergyTask
from ..environment.validator import check_allocation
from .config import DataSpec
from .prompts import DEFAULT_SYSTEM_PROMPT

IGNORE_INDEX = -100
PAD_LABEL = IGNORE_INDEX


class SFTDataError(ValueError):
    """Raised when an SFT example cannot be built safely."""


class OverlongSFTExample(SFTDataError):
    """Raised when a prompt or completion exceeds its token budget."""

    def __init__(self, reason: str, prompt_tokens: int, completion_tokens: int) -> None:
        super().__init__(reason)
        self.reason = reason
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = prompt_tokens + completion_tokens


@dataclass(frozen=True)
class FilteredExample:
    task_id: str
    reason: str
    prompt_tokens: int
    completion_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "reason": self.reason,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
        }


@dataclass(frozen=True)
class SFTTokenizedExample:
    """One fully tokenised example with masked prompt labels."""

    task_id: str
    prompt: str
    target: str
    input_ids: tuple[int, ...]
    attention_mask: tuple[int, ...]
    labels: tuple[int, ...]
    prompt_tokens: int
    completion_tokens: int
    max_seq_length: int
    is_feasible: bool = True

    def __post_init__(self) -> None:
        if not self.input_ids:
            raise SFTDataError("input_ids must not be empty")
        if len(self.input_ids) != len(self.attention_mask) or len(self.input_ids) != len(
            self.labels
        ):
            raise SFTDataError("input_ids, attention_mask and labels must have equal length")
        if len(self.input_ids) > self.max_seq_length:
            raise SFTDataError("tokenised example exceeds max_seq_length")
        if self.prompt_tokens < 1 or self.completion_tokens < 1:
            raise SFTDataError("prompt and completion must both contain tokens")
        if self.prompt_tokens + self.completion_tokens != len(self.input_ids):
            raise SFTDataError("prompt/completion lengths do not match input_ids")
        if any(label != IGNORE_INDEX for label in self.labels[: self.prompt_tokens]):
            raise SFTDataError("prompt tokens must be masked with -100")
        if any(label == IGNORE_INDEX for label in self.labels[self.prompt_tokens :]):
            raise SFTDataError("assistant completion tokens must be supervised")
        if not any(mask == 1 for mask in self.attention_mask):
            raise SFTDataError("attention_mask must contain at least one real token")

    def to_dataset_row(self) -> dict[str, Any]:
        return {
            "input_ids": list(self.input_ids),
            "attention_mask": list(self.attention_mask),
            "labels": list(self.labels),
            "example_feasible": self.is_feasible,
        }


@dataclass(frozen=True)
class SFTDataStats:
    total: int
    kept: int
    filtered: int
    filtered_fraction: float
    feasible_count: int
    infeasible_count: int
    filter_reasons: Mapping[str, int]
    total_prompt_tokens: int
    total_completion_tokens: int
    max_prompt_tokens: int
    max_completion_tokens: int
    max_total_tokens: int
    mean_prompt_tokens: float
    mean_completion_tokens: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "kept": self.kept,
            "filtered": self.filtered,
            "filtered_fraction": self.filtered_fraction,
            "feasible_count": self.feasible_count,
            "infeasible_count": self.infeasible_count,
            "filter_reasons": dict(self.filter_reasons),
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "max_prompt_tokens": self.max_prompt_tokens,
            "max_completion_tokens": self.max_completion_tokens,
            "max_total_tokens": self.max_total_tokens,
            "mean_prompt_tokens": self.mean_prompt_tokens,
            "mean_completion_tokens": self.mean_completion_tokens,
        }


@dataclass(frozen=True)
class SFTDataBuild:
    examples: tuple[SFTTokenizedExample, ...]
    filtered: tuple[FilteredExample, ...]
    stats: SFTDataStats

    def to_dict(self) -> dict[str, Any]:
        return {
            "stats": self.stats.to_dict(),
            "filtered": [item.to_dict() for item in self.filtered],
        }


class TokenizedSFTDataset:
    """Lightweight dataset returning tokenised rows without importing torch."""

    def __init__(self, examples: Sequence[SFTTokenizedExample]) -> None:
        if not examples:
            raise SFTDataError("dataset must contain at least one example")
        self.examples = tuple(examples)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return self.examples[index].to_dataset_row()


def _normalise_token_ids(value: Any) -> list[int]:
    if isinstance(value, Mapping):
        value = value.get("input_ids")
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, list) and value and isinstance(value[0], list):
        value = value[0]
    if not isinstance(value, list) or not value:
        raise SFTDataError("chat template did not return a non-empty token id list")
    ids: list[int] = []
    for token in value:
        if isinstance(token, bool) or not isinstance(token, int):
            raise SFTDataError("chat template returned a non-integer token id")
        ids.append(token)
    return ids


def _apply_chat_template(
    tokenizer: Any,
    messages: Sequence[Mapping[str, str]],
    *,
    add_generation_prompt: bool,
) -> list[int]:
    try:
        encoded = tokenizer.apply_chat_template(
            list(messages),
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
        )
    except TypeError:
        encoded = tokenizer.apply_chat_template(
            list(messages),
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
            return_dict=False,
        )
    return _normalise_token_ids(encoded)


def _ensure_eos(completion_ids: list[int], eos_token_id: int | None) -> list[int]:
    if eos_token_id is None:
        return completion_ids
    if eos_token_id in completion_ids[-4:]:
        return completion_ids
    return [*completion_ids, eos_token_id]


def render_chat_prompt_ids(
    tokenizer: Any,
    user_prompt: str,
    *,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> list[int]:
    """Tokenised chat prefix used identically for training and evaluation."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    return _apply_chat_template(tokenizer, messages, add_generation_prompt=True)


def format_sft_example(
    tokenizer: Any,
    record: Any,
    data: DataSpec,
) -> SFTTokenizedExample:
    """Tokenise one Phase 2 record with completion-only labels.

    Raises :class:`OverlongSFTExample` when a budget is exceeded.  It never
    truncates a target.
    """
    prompt_messages = [
        {"role": "system", "content": data.system_prompt},
        {"role": "user", "content": record.prompt},
    ]
    full_messages = [
        *prompt_messages,
        {"role": "assistant", "content": record.target},
    ]
    prompt_ids = _apply_chat_template(tokenizer, prompt_messages, add_generation_prompt=True)
    full_ids = _apply_chat_template(tokenizer, full_messages, add_generation_prompt=False)
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise SFTDataError(
            f"{record.task.task_id}: assistant formatting is not a prefix of the full chat"
        )
    completion_ids = full_ids[len(prompt_ids) :]
    if not completion_ids:
        raise SFTDataError(f"{record.task.task_id}: assistant target produced no tokens")
    completion_ids = _ensure_eos(completion_ids, getattr(tokenizer, "eos_token_id", None))
    input_ids = prompt_ids + completion_ids
    labels = [IGNORE_INDEX] * len(prompt_ids) + completion_ids
    attention_mask = [1] * len(input_ids)

    prompt_tokens = len(prompt_ids)
    completion_tokens = len(completion_ids)
    if prompt_tokens > data.max_prompt_tokens:
        raise OverlongSFTExample("prompt_over_budget", prompt_tokens, completion_tokens)
    if completion_tokens > data.max_completion_tokens:
        raise OverlongSFTExample("completion_over_budget", prompt_tokens, completion_tokens)
    if len(input_ids) > data.max_seq_length:
        raise OverlongSFTExample("sequence_over_budget", prompt_tokens, completion_tokens)

    return SFTTokenizedExample(
        task_id=record.task.task_id,
        prompt=record.prompt,
        target=record.target,
        input_ids=tuple(input_ids),
        attention_mask=tuple(attention_mask),
        labels=tuple(labels),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        max_seq_length=data.max_seq_length,
        is_feasible=bool(record.reference.feasible),
    )


def validate_record_target(record: Any, tolerance: float = DEFAULT_TOLERANCE) -> None:
    """Check that a generated record has a schema-valid, solver-consistent target."""
    task: EnergyTask = record.task
    if record.prompt != render_prompt(task):
        raise SFTDataError(f"{task.task_id}: prompt does not match the canonical task template")
    if record.target != build_target(task, record.reference):
        raise SFTDataError(f"{task.task_id}: target is not the canonical reference target")
    parsed = parse_response(record.target)
    if not parsed.schema_ok or parsed.prediction is None:
        raise SFTDataError(f"{task.task_id}: target is not schema-valid JSON")
    prediction = parsed.prediction
    reference = record.reference
    if prediction.feasible != reference.feasible:
        raise SFTDataError(f"{task.task_id}: target feasibility disagrees with reference")
    if reference.feasible:
        if reference.allocation is None:
            raise SFTDataError(f"{task.task_id}: feasible reference has no allocation")
        if prediction.allocation != reference.allocation:
            raise SFTDataError(f"{task.task_id}: target allocation differs from reference")
        if not check_allocation(task, reference.allocation, tolerance).valid:
            raise SFTDataError(f"{task.task_id}: reference allocation is physically invalid")
        expected_cost = reference.allocation.cost(task)
        if reference.objective_value is None or abs(expected_cost - reference.objective_value) > (
            tolerance * max(1.0, abs(expected_cost), abs(reference.objective_value or 0.0))
        ):
            raise SFTDataError(f"{task.task_id}: reference objective does not match allocation cost")
    else:
        if reference.infeasibility_reason is None:
            raise SFTDataError(f"{task.task_id}: infeasible reference has no reason")
        if prediction.reason != reference.infeasibility_reason:
            raise SFTDataError(f"{task.task_id}: target reason differs from reference")


def load_split_records(dataset_dir: str | Path, split: str) -> list[Any]:
    """Read one JSONL split and verify every record declares the expected split."""
    from ..data.dataset import read_jsonl

    directory = Path(dataset_dir)
    path = directory / f"{split}.jsonl"
    metadata_path = directory / "dataset_meta.json"
    if not path.exists():
        raise SFTDataError(f"missing dataset split: {path}")
    if not metadata_path.exists():
        raise SFTDataError(f"missing dataset manifest: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    manifest = metadata.get("manifest")
    if not isinstance(manifest, dict) or manifest.get("prompt_version") != PROMPT_VERSION:
        raise SFTDataError("dataset manifest is missing or uses a stale prompt version")
    entry = manifest.get("split_files", {}).get(split)
    if not isinstance(entry, dict) or entry.get("path") != path.name:
        raise SFTDataError(f"dataset manifest has no valid entry for split {split!r}")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != entry.get("sha256"):
        raise SFTDataError(f"dataset split {split!r} hash does not match its manifest")
    records = read_jsonl(path)
    if len(records) != entry.get("count"):
        raise SFTDataError(f"dataset split {split!r} count does not match its manifest")
    if not records:
        raise SFTDataError(f"dataset split is empty: {path}")
    for record in records:
        if record.task.split != split:
            raise SFTDataError(
                f"{record.task.task_id}: expected split {split!r}, got {record.task.split!r}"
            )
        validate_record_target(record)
    return records


def prepare_sft_examples(
    records: Sequence[Any],
    tokenizer: Any,
    data: DataSpec,
    *,
    expected_split: str | None = None,
) -> SFTDataBuild:
    """Tokenise records, filtering overlong examples with explicit diagnostics."""
    if not records:
        raise SFTDataError("no records supplied for SFT preparation")
    examples: list[SFTTokenizedExample] = []
    filtered: list[FilteredExample] = []
    reasons: dict[str, int] = {}
    prompt_lengths: list[int] = []
    completion_lengths: list[int] = []

    for record in records:
        if expected_split is not None and record.task.split != expected_split:
            raise SFTDataError(
                f"{record.task.task_id}: refusing to train on split {record.task.split!r}"
            )
        validate_record_target(record)
        try:
            example = format_sft_example(tokenizer, record, data)
        except OverlongSFTExample as exc:
            if not data.filter_overlong:
                raise SFTDataError(
                    f"{record.task.task_id}: {exc.reason} "
                    f"(prompt={exc.prompt_tokens}, completion={exc.completion_tokens})"
                ) from exc
            filtered.append(
                FilteredExample(
                    task_id=record.task.task_id,
                    reason=exc.reason,
                    prompt_tokens=exc.prompt_tokens,
                    completion_tokens=exc.completion_tokens,
                )
            )
            reasons[exc.reason] = reasons.get(exc.reason, 0) + 1
            continue
        examples.append(example)
        prompt_lengths.append(example.prompt_tokens)
        completion_lengths.append(example.completion_tokens)

    total = len(records)
    if not examples:
        raise SFTDataError("all examples were filtered; refusing to train on an empty dataset")
    filtered_fraction = len(filtered) / total
    if filtered_fraction > data.max_filtered_fraction:
        raise SFTDataError(
            f"filtered fraction {filtered_fraction:.3f} exceeds "
            f"data.max_filtered_fraction={data.max_filtered_fraction:.3f}"
        )

    stats = SFTDataStats(
        total=total,
        kept=len(examples),
        filtered=len(filtered),
        filtered_fraction=filtered_fraction,
        feasible_count=sum(1 for example in examples if example.is_feasible),
        infeasible_count=sum(1 for example in examples if not example.is_feasible),
        filter_reasons=dict(sorted(reasons.items())),
        total_prompt_tokens=sum(prompt_lengths),
        total_completion_tokens=sum(completion_lengths),
        max_prompt_tokens=max(prompt_lengths),
        max_completion_tokens=max(completion_lengths),
        max_total_tokens=max(p + c for p, c in zip(prompt_lengths, completion_lengths)),
        mean_prompt_tokens=sum(prompt_lengths) / len(prompt_lengths),
        mean_completion_tokens=sum(completion_lengths) / len(completion_lengths),
    )
    return SFTDataBuild(examples=tuple(examples), filtered=tuple(filtered), stats=stats)


def _pad_batch(
    features: Sequence[Mapping[str, Sequence[int]]],
    pad_token_id: int,
    pad_to_multiple_of: int | None = None,
) -> dict[str, list[list[int]]]:
    if not features:
        raise SFTDataError("cannot pad an empty batch")
    max_length = max(len(feature["input_ids"]) for feature in features)
    if pad_to_multiple_of is not None:
        if pad_to_multiple_of < 1:
            raise SFTDataError("pad_to_multiple_of must be positive")
        remainder = max_length % pad_to_multiple_of
        if remainder:
            max_length += pad_to_multiple_of - remainder
    input_ids: list[list[int]] = []
    attention_mask: list[list[int]] = []
    labels: list[list[int]] = []
    for feature in features:
        ids = list(feature["input_ids"])
        mask = list(feature["attention_mask"])
        target = list(feature["labels"])
        if len(ids) != len(mask) or len(ids) != len(target):
            raise SFTDataError("batch feature arrays have inconsistent lengths")
        padding = max_length - len(ids)
        input_ids.append(ids + [pad_token_id] * padding)
        attention_mask.append(mask + [0] * padding)
        labels.append(target + [PAD_LABEL] * padding)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


class SFTDataCollator:
    """Right-pad a batch and keep every padding label masked."""

    def __init__(self, tokenizer: Any, pad_to_multiple_of: int | None = None) -> None:
        pad_token_id = getattr(tokenizer, "pad_token_id", None)
        if pad_token_id is None:
            raise SFTDataError("tokenizer.pad_token_id must be set before training")
        self.pad_token_id = int(pad_token_id)
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        import torch  # local import keeps CPU-only imports light

        batch = _pad_batch(features, self.pad_token_id, self.pad_to_multiple_of)
        tensors = {key: torch.tensor(value, dtype=torch.long) for key, value in batch.items()}
        if any("example_feasible" not in feature for feature in features):
            raise SFTDataError("every SFT row must carry its feasibility class")
        tensors["example_feasible"] = torch.tensor(
            [bool(feature["example_feasible"]) for feature in features],
            dtype=torch.bool,
        )
        return tensors
