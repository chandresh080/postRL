"""Parsing of free-form model responses into a strict prediction schema.

The parser deliberately accepts a single JSON object wrapped in prose or a code
fence, because instruction-tuned models often add explanation around their answer.
It rejects multiple objects, additional root/allocation keys, non-finite numbers
and inconsistent feasibility declarations.  It does *not* reject negative
allocations: those are structural numbers and are reported later as physical
constraint violations by the validator.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

from .schema import (
    ALLOCATION_KEYS,
    REASON_CODES,
    Allocation,
    Prediction,
)

# Parse error categories.  These are stable strings so rewards and reports can
# depend on them without depending on free-form text.
INVALID_JSON = "invalid_json"
MISSING_FIELD = "missing_field"
EXTRA_FIELD = "extra_field"
WRONG_TYPE = "wrong_type"
NON_FINITE = "non_finite"
INVALID_REASON = "invalid_reason"
INCONSISTENT_SCHEMA = "inconsistent_schema"

ROOT_KEYS: frozenset[str] = frozenset({"feasible", "reason", "allocation"})


@dataclass(frozen=True)
class ParseResult:
    """Outcome of parsing one raw model response."""

    raw: str
    prediction: Prediction | None
    parse_ok: bool
    schema_ok: bool
    text_is_clean: bool
    error: str | None
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "parse_ok": self.parse_ok,
            "schema_ok": self.schema_ok,
            "text_is_clean": self.text_is_clean,
            "error": self.error,
            "detail": self.detail,
            "prediction": None if self.prediction is None else self.prediction.to_dict(),
        }


def _strip_single_code_fence(text: str) -> tuple[str, bool]:
    """Remove one surrounding Markdown code fence, returning (text, fenced)."""
    stripped = text.strip()
    if not (stripped.startswith("```") and stripped.endswith("```")):
        return stripped, False
    inner = stripped[3:-3]
    if "\n" in inner:
        first, rest = inner.split("\n", 1)
        if first.strip().lower() in {"", "json"}:
            inner = rest
    return inner.strip(), True


def _extract_single_object(text: str) -> str | None:
    """Return the single balanced top-level JSON object, or ``None``.

    Braces inside JSON strings are ignored.  A second object or unbalanced
    trailing braces make the extraction ambiguous and therefore invalid.
    """
    start = text.find("{")
    if start < 0:
        return None

    depth = 0
    in_string = False
    escaped = False
    end: int | None = None
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth < 0:
                return None
            if depth == 0:
                end = index + 1
                break

    if end is None:
        return None
    remainder = text[end:]
    if "{" in remainder or "}" in remainder:
        return None
    return text[start:end]


def _fail(
    raw: str,
    *,
    parse_ok: bool,
    text_is_clean: bool,
    error: str,
    detail: str,
) -> ParseResult:
    return ParseResult(
        raw=raw,
        prediction=None,
        parse_ok=parse_ok,
        schema_ok=False,
        text_is_clean=text_is_clean,
        error=error,
        detail=detail,
    )


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build a JSON object while rejecting duplicate keys instead of last-key-wins."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _parse_allocation(raw: str, value: Any, text_is_clean: bool) -> tuple[Allocation | None, str | None, str]:
    if not isinstance(value, dict):
        return None, WRONG_TYPE, "allocation must be an object"
    keys = set(value)
    missing = sorted(ALLOCATION_KEYS - keys)
    extra = sorted(keys - ALLOCATION_KEYS)
    if missing:
        return None, MISSING_FIELD, f"allocation missing fields: {missing}"
    if extra:
        return None, EXTRA_FIELD, f"allocation has unexpected fields: {extra}"

    numbers: dict[str, float] = {}
    for key in ALLOCATION_KEYS:
        number = value[key]
        if not _is_number(number):
            return None, WRONG_TYPE, f"allocation field {key} must be a number"
        number = float(number)
        if not math.isfinite(number):
            return None, NON_FINITE, f"allocation field {key} must be finite"
        numbers[key] = number
    return Allocation.from_dict(numbers), None, ""


def parse_response(raw: str) -> ParseResult:
    """Parse a raw model response into a :class:`Prediction` when possible."""
    if not isinstance(raw, str):
        raise TypeError("raw response must be a string")

    raw_trimmed = raw.strip()
    text, _fenced = _strip_single_code_fence(raw)
    extracted = _extract_single_object(text)
    if extracted is None:
        return _fail(
            raw,
            parse_ok=False,
            text_is_clean=False,
            error=INVALID_JSON,
            detail="response must contain exactly one JSON object",
        )

    text_is_clean = extracted == raw_trimmed
    try:
        payload = json.loads(extracted, object_pairs_hook=_reject_duplicate_keys)
    except (json.JSONDecodeError, ValueError) as exc:
        return _fail(
            raw,
            parse_ok=False,
            text_is_clean=text_is_clean,
            error=INVALID_JSON,
            detail=f"invalid JSON: {exc}",
        )

    if not isinstance(payload, dict):
        return _fail(
            raw,
            parse_ok=True,
            text_is_clean=text_is_clean,
            error=WRONG_TYPE,
            detail="root JSON value must be an object",
        )

    keys = set(payload)
    missing = sorted(ROOT_KEYS - keys)
    extra = sorted(keys - ROOT_KEYS)
    if missing:
        return _fail(
            raw,
            parse_ok=True,
            text_is_clean=text_is_clean,
            error=MISSING_FIELD,
            detail=f"root object missing fields: {missing}",
        )
    if extra:
        return _fail(
            raw,
            parse_ok=True,
            text_is_clean=text_is_clean,
            error=EXTRA_FIELD,
            detail=f"root object has unexpected fields: {extra}",
        )

    feasible = payload["feasible"]
    if not isinstance(feasible, bool):
        return _fail(
            raw,
            parse_ok=True,
            text_is_clean=text_is_clean,
            error=WRONG_TYPE,
            detail="feasible must be a boolean",
        )

    reason = payload["reason"]
    allocation_value = payload["allocation"]

    if feasible:
        if reason is not None:
            return _fail(
                raw,
                parse_ok=True,
                text_is_clean=text_is_clean,
                error=INCONSISTENT_SCHEMA,
                detail="feasible prediction must have reason set to null",
            )
        if allocation_value is None:
            return _fail(
                raw,
                parse_ok=True,
                text_is_clean=text_is_clean,
                error=INCONSISTENT_SCHEMA,
                detail="feasible prediction must include an allocation",
            )
        allocation, error, detail = _parse_allocation(raw, allocation_value, text_is_clean)
        if error is not None:
            return _fail(
                raw,
                parse_ok=True,
                text_is_clean=text_is_clean,
                error=error,
                detail=detail,
            )
        return ParseResult(
            raw=raw,
            prediction=Prediction(feasible=True, reason=None, allocation=allocation),
            parse_ok=True,
            schema_ok=True,
            text_is_clean=text_is_clean,
            error=None,
            detail="",
        )

    if not isinstance(reason, str) or reason not in REASON_CODES:
        return _fail(
            raw,
            parse_ok=True,
            text_is_clean=text_is_clean,
            error=INVALID_REASON,
            detail=f"reason must be one of {sorted(REASON_CODES)}",
        )
    if allocation_value is not None:
        return _fail(
            raw,
            parse_ok=True,
            text_is_clean=text_is_clean,
            error=INCONSISTENT_SCHEMA,
            detail="infeasible prediction must have allocation set to null",
        )
    return ParseResult(
        raw=raw,
        prediction=Prediction(feasible=False, reason=reason, allocation=None),
        parse_ok=True,
        schema_ok=True,
        text_is_clean=text_is_clean,
        error=None,
        detail="",
    )
