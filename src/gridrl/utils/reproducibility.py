"""Reproducibility helpers shared by data generation, solving, evaluation, and training."""

from __future__ import annotations

import os
import random
from typing import Any

import numpy as np


def seed_everything(seed: int, *, deterministic_torch: bool = False) -> np.random.Generator:
    """Seed Python and NumPy and return a fresh NumPy generator.

    PyTorch is seeded only when it is already importable; the core data pipeline does not
    require PyTorch.  Setting ``deterministic_torch`` additionally requests deterministic
    cuDNN behaviour when PyTorch is available.
    """
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return np.random.default_rng(seed)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic_torch:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True)
        except (AttributeError, RuntimeError):
            pass
    return np.random.default_rng(seed)


def derive_split_seed(base_seed: int, split_name: str) -> int:
    """Derive an independent deterministic seed for a named split."""
    import zlib

    return (base_seed * 1_000_003 + zlib.crc32(split_name.encode("utf-8"))) % (2**32)


def as_jsonable(value: Any) -> Any:
    """Recursively convert NumPy scalars for JSON serialisation."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): as_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [as_jsonable(item) for item in value]
    return value
