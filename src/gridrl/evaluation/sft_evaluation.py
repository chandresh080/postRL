"""Base-vs-SFT evaluation for PostRL Phase 3.

Every response is scored with the Phase 2 independent validator, never with the
reference solver's stored answer and never with a training-time loss.  Base and SFT
models use identical chat prompts, identical greedy decoding settings and identical
Phase 2 tasks.
"""

from __future__ import annotations

import hashlib
import json
import os
import statistics
import time
from collections import Counter
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ..environment.validator import validate
from ..training.config import EvaluationSpec, load_sft_config
from ..training.modeling import (
    collect_environment,
    load_base_model,
    load_tokenizer,
    measure_vram,
    preflight,
    release_model,
)
from ..training.sft import compute_source_fingerprint, runtime_fingerprint
from ..training.sft_data import (
    load_split_records,
    render_chat_prompt_ids,
)
from .metrics import (
    OptimalityRecord,
    optimality_record,
    summarise_optimality,
)

COMPARISON_KEYS = (
    "json_parse_rate",
    "clean_json_rate",
    "schema_valid_rate",
    "feasibility_accuracy",
    "strict_task_valid_response_rate",
    "task_valid_response_rate",
    "feasible_task_allocation_valid_rate",
    "false_feasible_claim_rate",
    "false_infeasible_claim_rate",
    "infeasibility_reason_accuracy",
    "optimality_success_rate",
    "conditional_optimality_success_rate",
)


class EvaluationError(RuntimeError):
    """Raised when an SFT evaluation artefact cannot be produced safely."""


@dataclass(frozen=True)
class ExampleEvaluation:
    task_id: str
    split: str
    family: str
    task_feasible: bool
    predicted_feasible: bool | None
    predicted_reason: str | None
    correctness: str
    parse_ok: bool
    schema_ok: bool
    text_is_clean: bool
    allocation_valid: bool
    reason_matches: bool | None
    task_infeasibility_reason: str | None
    error_categories: tuple[str, ...]
    raw_response: str
    latency_seconds: float
    prompt_tokens: int
    output_tokens: int
    hit_max_new_tokens: bool
    optimality_valid: bool
    optimality_gap: float | None
    model_cost: float | None
    optimal_cost: float | None
    excluded_reason: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "split": self.split,
            "family": self.family,
            "task_feasible": self.task_feasible,
            "predicted_feasible": self.predicted_feasible,
            "predicted_reason": self.predicted_reason,
            "correctness": self.correctness,
            "parse_ok": self.parse_ok,
            "schema_ok": self.schema_ok,
            "text_is_clean": self.text_is_clean,
            "allocation_valid": self.allocation_valid,
            "reason_matches": self.reason_matches,
            "task_infeasibility_reason": self.task_infeasibility_reason,
            "error_categories": list(self.error_categories),
            "raw_response": self.raw_response,
            "latency_seconds": self.latency_seconds,
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "hit_max_new_tokens": self.hit_max_new_tokens,
            "optimality_valid": self.optimality_valid,
            "optimality_gap": self.optimality_gap,
            "model_cost": self.model_cost,
            "optimal_cost": self.optimal_cost,
            "excluded_reason": self.excluded_reason,
        }

    def optimality_record(self) -> OptimalityRecord:
        return OptimalityRecord(
            task_id=self.task_id,
            valid=self.optimality_valid,
            gap=self.optimality_gap,
            model_cost=self.model_cost,
            optimal_cost=self.optimal_cost,
            excluded_reason=self.excluded_reason,
        )


def _write_json(path: Path, payload: Any, *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise EvaluationError(
            f"refusing to overwrite existing artefact {path}; pass overwrite=True "
            "or choose a fresh output directory"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _write_jsonl(path: Path, rows: list[dict[str, Any]], *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise EvaluationError(
            f"refusing to overwrite existing artefact {path}; pass overwrite=True "
            "or choose a fresh output directory"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, default=str) + "\n")
    os.replace(temporary, path)


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
    return ordered[index]


def _distribution(values: list[float]) -> dict[str, Any]:
    return {
        "count": len(values),
        "total": sum(values) if values else 0.0,
        "mean": _mean(values),
        "median": _median(values),
        "p95": _percentile(values, 0.95),
        "min": min(values) if values else None,
        "max": max(values) if values else None,
    }


def file_sha256(path: str | Path) -> str:
    """Return the SHA-256 digest of one completed evaluation artefact."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def directory_sha256(directory: str | Path) -> str:
    """Fingerprint a directory by sorted relative paths and exact file bytes."""
    root = Path(directory)
    if not root.is_dir():
        raise EvaluationError(f"artifact directory does not exist: {root}")
    files: list[Path] = []
    for path in root.rglob("*"):
        if path.is_symlink():
            raise EvaluationError(f"artifact directory contains a symlink: {path}")
        if path.is_file():
            files.append(path)
    digest = hashlib.sha256()
    for path in sorted(files, key=lambda item: item.relative_to(root).as_posix()):
        relative = path.relative_to(root).as_posix().encode("utf-8")
        payload = path.read_bytes()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


def generate_response(
    model: Any,
    tokenizer: Any,
    prompt_ids: list[int],
    *,
    max_new_tokens: int,
) -> tuple[str, int, bool]:
    """Greedy generation with the single supported Phase 3 decoding recipe."""
    import torch

    device = next(model.parameters()).device
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    with torch.inference_mode():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            pad_token_id=getattr(tokenizer, "pad_token_id", None),
            eos_token_id=getattr(tokenizer, "eos_token_id", None),
        )
    generated = output[0, input_ids.shape[1] :].detach().cpu().tolist()
    text = tokenizer.decode(generated, skip_special_tokens=True)
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    hit_limit = len(generated) >= max_new_tokens and (
        eos_token_id is None or not generated or generated[-1] != eos_token_id
    )
    return text, len(generated), hit_limit


def evaluate_split(
    model: Any,
    tokenizer: Any,
    records: list[Any],
    spec: EvaluationSpec,
    *,
    split: str,
    system_prompt: str,
    max_examples: int | None = None,
) -> list[ExampleEvaluation]:
    """Evaluate one split with greedy decoding and Phase 2 validation."""
    if spec.do_sample or spec.num_beams != 1:
        raise EvaluationError("Phase 3 evaluation must be greedy (do_sample=False, num_beams=1)")
    if spec.batch_size != 1:
        raise EvaluationError(
            "Phase 3 evaluation currently supports batch_size=1 only; refusing to "
            "silently ignore the configured batch size"
        )
    limit = spec.max_examples_per_split if max_examples is None else max_examples
    selected = records if limit is None else records[:limit]
    results: list[ExampleEvaluation] = []
    model.eval()
    for record in selected:
        prompt_ids = render_chat_prompt_ids(
            tokenizer, record.prompt, system_prompt=system_prompt
        )
        started = time.perf_counter()
        text, output_tokens, hit_limit = generate_response(
            model, tokenizer, prompt_ids, max_new_tokens=spec.max_new_tokens
        )
        latency = time.perf_counter() - started
        validation = validate(record.task, text)
        optimality = optimality_record(record.task, text, record.reference)
        results.append(
            ExampleEvaluation(
                task_id=record.task.task_id,
                split=split,
                family=record.task.family,
                task_feasible=validation.task_feasible,
                predicted_feasible=validation.predicted_feasible,
                predicted_reason=validation.predicted_reason,
                correctness=validation.correctness.value,
                parse_ok=validation.parse_ok,
                schema_ok=validation.schema_ok,
                text_is_clean=validation.text_is_clean,
                allocation_valid=validation.allocation_valid,
                reason_matches=validation.reason_matches,
                task_infeasibility_reason=validation.task_feasibility.reason,
                error_categories=validation.error_categories,
                raw_response=text,
                latency_seconds=latency,
                prompt_tokens=len(prompt_ids),
                output_tokens=output_tokens,
                hit_max_new_tokens=hit_limit,
                optimality_valid=optimality.valid,
                optimality_gap=optimality.gap,
                model_cost=optimality.model_cost,
                optimal_cost=optimality.optimal_cost,
                excluded_reason=optimality.excluded_reason,
            )
        )
    return results


def summarise_split(
    results: list[ExampleEvaluation],
    *,
    split: str,
    model_label: str,
    max_new_tokens: int,
    dataset_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Aggregate the requested rates, optimality gaps and cost metrics."""
    total = len(results)
    if total == 0:
        raise EvaluationError(f"no evaluation results for split {split!r}")
    parse_ok = sum(1 for item in results if item.parse_ok)
    schema_ok = sum(1 for item in results if item.schema_ok)
    clean_json = sum(1 for item in results if item.text_is_clean)
    allocation_valid = sum(1 for item in results if item.allocation_valid)
    feasible_claims = sum(1 for item in results if item.predicted_feasible is True)
    infeasible_claims = sum(1 for item in results if item.predicted_feasible is False)
    false_feasible = sum(
        1
        for item in results
        if item.predicted_feasible is True and not item.task_feasible
    )
    false_infeasible = sum(
        1
        for item in results
        if item.predicted_feasible is False and item.task_feasible
    )
    feasible_tasks = [item for item in results if item.task_feasible]
    infeasible_tasks = [item for item in results if not item.task_feasible]
    feasible_allocation_valid = sum(
        1
        for item in feasible_tasks
        if item.predicted_feasible is True and item.allocation_valid
    )
    feasibility_correct = sum(
        1 for item in results if item.predicted_feasible is item.task_feasible
    )
    task_valid_responses = sum(
        1
        for item in results
        if (
            item.task_feasible
            and item.predicted_feasible is True
            and item.allocation_valid
        )
        or (
            not item.task_feasible
            and item.predicted_feasible is False
            and item.reason_matches is True
        )
    )
    reason_matches = sum(1 for item in infeasible_tasks if item.reason_matches is True)
    strict_task_valid_responses = sum(
        1
        for item in results
        if item.text_is_clean
        and (
            (
                item.task_feasible
                and item.predicted_feasible is True
                and item.allocation_valid
            )
            or (
                not item.task_feasible
                and item.predicted_feasible is False
                and item.reason_matches is True
            )
        )
    )

    optimality = summarise_optimality(item.optimality_record() for item in results)
    optimality_successes = optimality.within_tolerance
    optimality_eligible = optimality.eligible_count
    latencies = [item.latency_seconds for item in results]
    output_tokens = [float(item.output_tokens) for item in results]
    prompt_tokens = [float(item.prompt_tokens) for item in results]
    correctness_counts = Counter(item.correctness for item in results)


    by_family: dict[str, Any] = {}
    for family in sorted({item.family for item in results}):
        members = [item for item in results if item.family == family]
        family_feasible = [item for item in members if item.task_feasible]
        family_infeasible = [item for item in members if not item.task_feasible]
        family_false_feasible = sum(
            item.predicted_feasible is True for item in family_infeasible
        )
        family_false_infeasible = sum(
            item.predicted_feasible is False for item in family_feasible
        )
        family_valid = sum(
            (
                item.task_feasible
                and item.predicted_feasible is True
                and item.allocation_valid
            )
            or (
                not item.task_feasible
                and item.predicted_feasible is False
                and item.reason_matches is True
            )
            for item in members
        )
        family_correct = sum(
            item.predicted_feasible is item.task_feasible for item in members
        )
        family_reason_matches = sum(
            item.reason_matches is True for item in family_infeasible
        )
        family_strict_valid = sum(
            (
                item.text_is_clean
                and item.task_feasible
                and item.predicted_feasible is True
                and item.allocation_valid
            )
            or (
                item.text_is_clean
                and not item.task_feasible
                and item.predicted_feasible is False
                and item.reason_matches is True
            )
            for item in members
        )
        family_clean_json = sum(item.text_is_clean for item in members)
        family_errors = Counter(
            error for item in members for error in item.error_categories
        )
        by_family[family] = {
            "count": len(members),
            "feasible_task_count": len(family_feasible),
            "infeasible_task_count": len(family_infeasible),
            "task_valid_response_count": family_valid,
            "task_valid_response_rate": family_valid / len(members),
            "strict_task_valid_response_count": family_strict_valid,
            "strict_task_valid_response_rate": family_strict_valid / len(members),
            "clean_json_count": family_clean_json,
            "clean_json_rate": family_clean_json / len(members),
            "allocation_valid_rate": (
                sum(item.allocation_valid for item in members) / len(members)
            ),
            "feasibility_accuracy": family_correct / len(members),
            "false_feasible_claim_count": family_false_feasible,
            "false_feasible_claim_rate": (
                family_false_feasible / len(family_infeasible)
                if family_infeasible else None
            ),
            "false_infeasible_claim_count": family_false_infeasible,
            "false_infeasible_claim_rate": (
                family_false_infeasible / len(family_feasible)
                if family_feasible else None
            ),
            "infeasibility_reason_accuracy": (
                family_reason_matches / len(family_infeasible)
                if family_infeasible else None
            ),
            "correctness_counts": dict(sorted(Counter(
                item.correctness for item in members
            ).items())),
            "error_category_counts": dict(sorted(family_errors.items())),
        }

    summary = {
        "model_label": model_label,
        "split": split,
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "count": total,
        "feasible_task_count": len(feasible_tasks),
        "infeasible_task_count": len(infeasible_tasks),
        "json_parse_count": parse_ok,
        "json_parse_rate": parse_ok / total,
        "clean_json_count": clean_json,
        "clean_json_rate": clean_json / total,
        "schema_valid_count": schema_ok,
        "schema_valid_rate": schema_ok / total,
        "allocation_valid_count": allocation_valid,
        "allocation_valid_rate": allocation_valid / total,
        "feasible_task_allocation_valid_count": feasible_allocation_valid,
        "feasible_task_allocation_valid_denominator": len(feasible_tasks),
        "feasible_task_allocation_valid_rate": (
            feasible_allocation_valid / len(feasible_tasks) if feasible_tasks else None
        ),
        "feasibility_correct_count": feasibility_correct,
        "feasibility_accuracy": feasibility_correct / total,
        "task_valid_response_count": task_valid_responses,
        "task_valid_response_rate": task_valid_responses / total,
        "strict_task_valid_response_count": strict_task_valid_responses,
        "strict_task_valid_response_rate": strict_task_valid_responses / total,
        "feasible_claim_count": feasible_claims,
        "feasible_claim_rate": feasible_claims / total,
        "infeasible_claim_count": infeasible_claims,
        "infeasible_claim_rate": infeasible_claims / total,
        "false_feasible_claim_count": false_feasible,
        "false_feasible_claim_denominator": len(infeasible_tasks),
        "false_feasible_claim_rate": (
            false_feasible / len(infeasible_tasks) if infeasible_tasks else None
        ),
        "false_infeasible_claim_count": false_infeasible,
        "false_infeasible_claim_denominator": len(feasible_tasks),
        "false_infeasible_claim_rate": (
            false_infeasible / len(feasible_tasks) if feasible_tasks else None
        ),
        "false_claim_count": false_feasible + false_infeasible,
        "false_claim_rate": (false_feasible + false_infeasible) / total,
        "infeasibility_reason_match_count": reason_matches,
        "infeasibility_reason_denominator": len(infeasible_tasks),
        "infeasibility_reason_accuracy": (
            reason_matches / len(infeasible_tasks) if infeasible_tasks else None
        ),
        "optimality_success_count": optimality_successes,
        "optimality_success_denominator": len(feasible_tasks),
        "optimality_success_rate": (
            optimality_successes / len(feasible_tasks) if feasible_tasks else None
        ),
        "conditional_optimality_success_count": optimality_successes,
        "conditional_optimality_success_denominator": optimality_eligible,
        "conditional_optimality_success_rate": (
            optimality_successes / optimality_eligible if optimality_eligible else None
        ),
        "task_ids": [item.task_id for item in results],
        "task_set_sha256": hashlib.sha256(
            "\n".join(item.task_id for item in results).encode("utf-8")
        ).hexdigest(),
        "correctness_counts": dict(sorted(correctness_counts.items())),
        "optimality": optimality.to_dict(),
        "latency_seconds": _distribution(latencies),
        "output_tokens": _distribution(output_tokens),
        "prompt_tokens": _distribution(prompt_tokens),
        "hit_max_new_tokens_count": sum(
            1 for item in results if item.hit_max_new_tokens
        ),
        "hit_max_new_tokens_rate": (
            sum(1 for item in results if item.hit_max_new_tokens) / total
        ),
        "max_new_tokens": max_new_tokens,
        "decoding": {
            "do_sample": False,
            "num_beams": 1,
            "max_new_tokens": max_new_tokens,
        },
    }
    summary["by_family"] = by_family
    return summary


def compare_summaries(
    base: dict[str, Any], sft: dict[str, Any], *, split: str
) -> dict[str, Any]:
    """Compare base and SFT summaries on the same split."""
    base_task_ids = base.get("task_ids")
    sft_task_ids = sft.get("task_ids")
    if (
        not isinstance(base_task_ids, list)
        or not isinstance(sft_task_ids, list)
        or not base_task_ids
        or base_task_ids != sft_task_ids
    ):
        raise EvaluationError(
            f"base and SFT evaluations do not contain the same ordered task IDs for {split!r}"
        )
    if base.get("dataset_manifest_sha256") != sft.get("dataset_manifest_sha256"):
        raise EvaluationError(
            f"base and SFT evaluations use different dataset manifests for {split!r}"
        )
    comparison: dict[str, Any] = {
        "split": split,
        "task_set_sha256": base.get("task_set_sha256"),
        "base_model_label": base["model_label"],
        "sft_model_label": sft["model_label"],
        "counts": {"base": base["count"], "sft": sft["count"]},
        "rates": {},
        "optimality": {},
        "latency_seconds": {"base": base["latency_seconds"], "sft": sft["latency_seconds"]},
        "output_tokens": {"base": base["output_tokens"], "sft": sft["output_tokens"]},
    }
    for key in COMPARISON_KEYS:
        base_value = base[key]
        sft_value = sft[key]
        delta = (
            sft_value - base_value
            if isinstance(base_value, (int, float))
            and isinstance(sft_value, (int, float))
            else None
        )
        comparison["rates"][key] = {
            "base": base_value,
            "sft": sft_value,
            "delta": delta,
        }
    base_families = base.get("by_family", {})
    sft_families = sft.get("by_family", {})
    if base_families or sft_families:
        if set(base_families) != set(sft_families):
            raise EvaluationError(
                f"base and SFT family breakdowns differ for {split!r}"
            )
        comparison["by_family"] = {}
        family_rate_keys = (
            "task_valid_response_rate",
            "strict_task_valid_response_rate",
            "clean_json_rate",
            "allocation_valid_rate",
            "feasibility_accuracy",
            "false_feasible_claim_rate",
            "false_infeasible_claim_rate",
            "infeasibility_reason_accuracy",
        )
        for family in sorted(base_families):
            base_family = base_families[family]
            sft_family = sft_families[family]
            if base_family.get("count") != sft_family.get("count"):
                raise EvaluationError(
                    f"base and SFT counts differ for family {family!r} in {split!r}"
                )
            family_payload: dict[str, Any] = {
                "count": base_family["count"],
                "feasible_task_count": base_family["feasible_task_count"],
                "infeasible_task_count": base_family["infeasible_task_count"],
                "rates": {},
            }
            for key in family_rate_keys:
                base_value = base_family.get(key)
                sft_value = sft_family.get(key)
                delta = (
                    sft_value - base_value
                    if isinstance(base_value, (int, float))
                    and isinstance(sft_value, (int, float))
                    else None
                )
                family_payload["rates"][key] = {
                    "base": base_value,
                    "sft": sft_value,
                    "delta": delta,
                }
            comparison["by_family"][family] = family_payload

    for key in ("mean", "median", "within_tolerance_fraction", "eligible_count"):
        base_value = base["optimality"].get(key)
        sft_value = sft["optimality"].get(key)
        delta = (
            sft_value - base_value
            if isinstance(base_value, (int, float)) and isinstance(sft_value, (int, float))
            else None
        )
        comparison["optimality"][key] = {
            "base": base_value,
            "sft": sft_value,
            "delta": delta,
        }
    comparison["notes"] = {
        "gap_direction": "lower_is_better",
        "false_claim_direction": "lower_is_better",
        "rate_direction": "higher_is_better",
    }
    return comparison


def evaluation_directory(output_dir: str | Path, model_label: str) -> Path:
    return Path(output_dir) / "evaluation" / model_label


def run_evaluation(
    config_path: str | Path,
    *,
    model_label: str,
    mode: str | None = None,
    adapter_dir: str | Path | None = None,
    project_root: str | Path | None = None,
    dataset_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    splits: tuple[str, ...] | None = None,
    gpu_index: int = 0,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Evaluate a base or adapter-augmented model on one explicitly chosen GPU.

    The evaluator keeps the established single-replica, greedy-decoding method but
    no longer rejects a machine with two visible T4s; the training launcher uses
    both devices and evaluation uses ``gpu_index``.
    """
    config = load_sft_config(config_path, mode=mode)
    overwrite = overwrite or config.evaluation.overwrite
    root = (
        Path(project_root)
        if project_root is not None
        else Path(config_path).resolve().parents[2]
    )
    environment = collect_environment()
    source_fingerprint = compute_source_fingerprint(root)
    runtime_provenance = runtime_fingerprint(environment)
    _, configured_dataset, configured_output = config.resolve_paths(root)
    dataset_path = (
        Path(dataset_dir) if dataset_dir is not None else configured_dataset
    )
    output = Path(output_dir) if output_dir is not None else configured_output
    directory = evaluation_directory(output, model_label)

    adapter_metadata: dict[str, Any] | None = None
    model_spec = config.model
    if adapter_dir is not None:
        adapter_path = Path(adapter_dir)
        if not adapter_path.exists():
            raise EvaluationError(f"adapter directory does not exist: {adapter_path}")
        if not (adapter_path / "adapter_config.json").exists():
            raise EvaluationError(
                f"adapter directory has no adapter_config.json: {adapter_path}"
            )
        metadata_path = adapter_path / "adapter_metadata.json"
        if not metadata_path.exists():
            raise EvaluationError(
                f"adapter directory has no adapter_metadata.json: {adapter_path}"
            )
        adapter_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if not isinstance(adapter_metadata, dict):
            raise EvaluationError("adapter metadata must be a JSON object")
        saved_model = adapter_metadata.get("model")
        if not isinstance(saved_model, dict):
            raise EvaluationError("adapter metadata has no model provenance")
        saved_model_id = saved_model.get("model_id")
        saved_revision = saved_model.get("resolved_revision")
        if saved_model_id != config.model.model_id or not isinstance(saved_revision, str) or not saved_revision:
            raise EvaluationError(
                "adapter model provenance is missing or does not match the configured base model"
            )
        if adapter_metadata.get("source_fingerprint") != source_fingerprint:
            raise EvaluationError(
                "adapter source fingerprint differs from the current training/evaluation source"
            )
        if adapter_metadata.get("runtime_fingerprint") != runtime_provenance:
            raise EvaluationError(
                "adapter runtime fingerprint differs from the current Python/CUDA/package environment"
            )
        model_spec = replace(config.model, revision=saved_revision)
    else:
        adapter_path = None

    adapter_sha256 = (
        None if adapter_path is None else directory_sha256(adapter_path)
    )

    dataset_manifest_path = dataset_path / "dataset_meta.json"
    if not dataset_manifest_path.exists():
        raise EvaluationError(f"missing dataset manifest: {dataset_manifest_path}")
    dataset_manifest = json.loads(
        dataset_manifest_path.read_text(encoding="utf-8")
    ).get("manifest")
    if not isinstance(dataset_manifest, dict):
        raise EvaluationError("dataset metadata does not contain a versioned manifest")
    dataset_manifest_sha256 = hashlib.sha256(
        dataset_manifest_path.read_bytes()
    ).hexdigest()

    hardware = preflight(
        require_t4=config.experiment.require_t4,
        require_single_gpu=False,
        gpu_index=gpu_index,
    )
    directory.mkdir(parents=True, exist_ok=True)
    vram: dict[str, Any] = {}
    model = None
    try:
        import torch

        torch.cuda.set_device(gpu_index)
        with measure_vram("tokenizer_load") as stage:
            tokenizer = load_tokenizer(model_spec)
        vram["tokenizer_load"] = stage
        with measure_vram("base_model_load") as stage:
            bundle = load_base_model(
                model_spec,
                config.quantization,
                device_map=f"cuda:{gpu_index}",
                expected_device_index=gpu_index,
            )
        model = bundle.model
        vram["base_model_load"] = stage
        if adapter_metadata is not None:
            expected_revision = adapter_metadata["model"]["resolved_revision"]
            if bundle.resolved_revision != expected_revision:
                raise EvaluationError(
                    "loaded base model revision does not match the adapter's recorded "
                    f"revision: expected {expected_revision}, got {bundle.resolved_revision}"
                )

        if adapter_path is not None:
            from peft import PeftModel

            with measure_vram("adapter_load") as stage:
                model = PeftModel.from_pretrained(
                    model, str(adapter_path), is_trainable=False
                )
            vram["adapter_load"] = stage
        model.eval()

        selected_splits = tuple(splits) if splits is not None else config.evaluation.splits
        summaries: dict[str, Any] = {}
        for split in selected_splits:
            records = load_split_records(dataset_path, split)
            results = evaluate_split(
                model,
                tokenizer,
                records,
                config.evaluation,
                split=split,
                system_prompt=config.data.system_prompt,
            )
            summary = summarise_split(
                results,
                split=split,
                model_label=model_label,
                max_new_tokens=config.evaluation.max_new_tokens,
                dataset_manifest_sha256=dataset_manifest_sha256,
            )
            _write_jsonl(
                directory / f"{split}.jsonl",
                [item.to_dict() for item in results],
                overwrite=overwrite,
            )
            _write_json(
                directory / f"{split}_summary.json",
                summary,
                overwrite=overwrite,
            )
            summaries[split] = summary

        evaluation_artifacts = {
            split: {
                "rows_sha256": file_sha256(directory / f"{split}.jsonl"),
                "summary_sha256": file_sha256(directory / f"{split}_summary.json"),
            }
            for split in selected_splits
        }
        meta = {
            "evaluation_schema_version": 2,
            "evaluation_artifacts": evaluation_artifacts,
            "adapter_sha256": adapter_sha256,
            "source_fingerprint": source_fingerprint,
            "runtime_fingerprint": runtime_provenance,
            "project_root": str(root.resolve()),
            "config": config.to_dict(),
            "model_label": model_label,
            "model": bundle.to_dict(),
            "dataset_manifest_sha256": dataset_manifest_sha256,
            "dataset_manifest": dataset_manifest,
            "adapter_dir": None if adapter_path is None else str(adapter_path),
            "hardware": hardware.to_dict(),
            "gpu_index": gpu_index,
            "environment": environment,
            "dataset_dir": str(dataset_path),
            "splits": list(selected_splits),
            "vram": vram,
        }
        _write_json(directory / "evaluation_meta.json", meta, overwrite=overwrite)
        return {"model_label": model_label, "directory": str(directory), "summaries": summaries}
    finally:
        if model is not None:
            with suppress(Exception):  # pragma: no cover - best-effort cleanup
                release_model(model)


def load_summary(directory: str | Path, split: str) -> dict[str, Any]:
    path = Path(directory) / f"{split}_summary.json"
    if not path.exists():
        raise EvaluationError(f"missing evaluation summary: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _verified_evaluation_summaries(
    directory: str | Path,
    *,
    expected_label: str,
    splits: tuple[str, ...],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load evaluation results only after verifying metadata and file contents."""
    root = Path(directory)
    metadata_path = root / "evaluation_meta.json"
    if not metadata_path.is_file():
        raise EvaluationError(
            f"{expected_label} evaluation metadata is missing: {metadata_path}"
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if (
        not isinstance(metadata, dict)
        or metadata.get("evaluation_schema_version") != 2
        or metadata.get("model_label") != expected_label
    ):
        raise EvaluationError(
            f"{expected_label} evaluation metadata is missing or uses an unsupported schema"
        )
    available_splits = metadata.get("splits")
    artifacts = metadata.get("evaluation_artifacts")
    if (
        not isinstance(available_splits, list)
        or not isinstance(artifacts, dict)
        or not set(splits).issubset(available_splits)
    ):
        raise EvaluationError(
            f"{expected_label} evaluation metadata does not cover requested splits {splits}"
        )

    adapter_dir = metadata.get("adapter_dir")
    adapter_digest = metadata.get("adapter_sha256")
    if adapter_dir is None:
        if adapter_digest is not None:
            raise EvaluationError(
                f"{expected_label} base evaluation unexpectedly records an adapter digest"
            )
    else:
        current_adapter = Path(adapter_dir)
        if not current_adapter.is_dir() or directory_sha256(current_adapter) != adapter_digest:
            raise EvaluationError(
                f"{expected_label} evaluation adapter contents no longer match its metadata"
            )

    summaries: dict[str, Any] = {}
    for split in splits:
        rows_path = root / f"{split}.jsonl"
        summary_path = root / f"{split}_summary.json"
        record = artifacts.get(split)
        if not rows_path.is_file() or not summary_path.is_file() or not isinstance(record, dict):
            raise EvaluationError(
                f"{expected_label}/{split} evaluation artifacts are incomplete"
            )
        if (
            record.get("rows_sha256") != file_sha256(rows_path)
            or record.get("summary_sha256") != file_sha256(summary_path)
        ):
            raise EvaluationError(
                f"{expected_label}/{split} evaluation artifacts changed after creation"
            )

        summary = load_summary(root, split)
        if (
            summary.get("model_label") != expected_label
            or summary.get("split") != split
            or summary.get("dataset_manifest_sha256")
            != metadata.get("dataset_manifest_sha256")
        ):
            raise EvaluationError(
                f"{expected_label}/{split} summary does not match its evaluation metadata"
            )
        with rows_path.open("r", encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        task_ids = summary.get("task_ids")
        observed_task_ids = [row.get("task_id") for row in rows]
        if (
            not isinstance(task_ids, list)
            or not task_ids
            or summary.get("count") != len(rows)
            or task_ids != observed_task_ids
            or any(row.get("split") != split for row in rows)
        ):
            raise EvaluationError(
                f"{expected_label}/{split} rows do not match the ordered summary task set"
            )
        summaries[split] = summary
    return metadata, summaries


def run_comparison(
    base_directory: str | Path,
    sft_directory: str | Path,
    *,
    output_path: str | Path,
    splits: tuple[str, ...] = ("test", "ood_test"),
    overwrite: bool = False,
) -> dict[str, Any]:
    """Build a base-vs-SFT comparison after verifying the exact source artifacts."""
    base_meta, base_summaries = _verified_evaluation_summaries(
        base_directory, expected_label="base", splits=splits
    )
    sft_meta, sft_summaries = _verified_evaluation_summaries(
        sft_directory, expected_label="sft", splits=splits
    )

    base_model = base_meta.get("model") or {}
    sft_model = sft_meta.get("model") or {}
    base_revision = base_model.get("resolved_revision")
    sft_revision = sft_model.get("resolved_revision")
    if (
        not isinstance(base_revision, str)
        or not base_revision
        or base_revision != sft_revision
        or base_model.get("model_id") != sft_model.get("model_id")
    ):
        raise EvaluationError(
            "base and SFT evaluations do not use the same immutable base-model revision"
        )
    if (
        not base_meta.get("dataset_manifest_sha256")
        or base_meta.get("dataset_manifest_sha256")
        != sft_meta.get("dataset_manifest_sha256")
    ):
        raise EvaluationError(
            "base and SFT evaluations do not use the same dataset manifest"
        )
    if (
        not base_meta.get("source_fingerprint")
        or base_meta.get("source_fingerprint") != sft_meta.get("source_fingerprint")
        or not base_meta.get("runtime_fingerprint")
        or base_meta.get("runtime_fingerprint") != sft_meta.get("runtime_fingerprint")
    ):
        raise EvaluationError(
            "base and SFT evaluations do not use the same source/runtime provenance"
        )
    base_root = base_meta.get("project_root")
    sft_root = sft_meta.get("project_root")
    if (
        not isinstance(base_root, str)
        or not isinstance(sft_root, str)
        or Path(base_root).resolve() != Path(sft_root).resolve()
    ):
        raise EvaluationError("base and SFT evaluations do not share a verifiable source root")
    current_source = compute_source_fingerprint(base_root)
    current_runtime = runtime_fingerprint(collect_environment())
    if (
        base_meta.get("source_fingerprint") != current_source
        or base_meta.get("runtime_fingerprint") != current_runtime
    ):
        raise EvaluationError(
            "saved evaluation provenance no longer matches the current source tree/runtime"
        )

    comparison: dict[str, Any] = {
        "splits": {},
        "base_directory": str(base_directory),
        "sft_directory": str(sft_directory),
    }
    for split in splits:
        comparison["splits"][split] = compare_summaries(
            base_summaries[split],
            sft_summaries[split],
            split=split,
        )
    _write_json(Path(output_path), comparison, overwrite=overwrite)
    return comparison
