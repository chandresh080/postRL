"""Shared prompt text for supervised fine-tuning and evaluation."""

from __future__ import annotations

DEFAULT_SYSTEM_PROMPT = (
    "You are a precise energy dispatch planner. Solve the single-hour allocation "
    "problem in the user message. Among physically feasible allocations, minimise "
    "total operating cost. If no feasible allocation exists, report infeasibility. "
    "Return exactly one JSON object using the requested schema. Do not add "
    "explanations, markdown, or extra keys."
)
