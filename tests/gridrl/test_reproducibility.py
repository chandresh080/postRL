"""Reproducibility-helper tests."""

from __future__ import annotations

import numpy as np

from gridrl.utils.reproducibility import as_jsonable, derive_split_seed, seed_everything


def test_seed_everything_is_deterministic() -> None:
    first = seed_everything(123)
    second = seed_everything(123)
    assert np.array_equal(first.random(10), second.random(10))


def test_seed_everything_rejects_invalid_seed() -> None:
    import pytest

    with pytest.raises(ValueError, match="non-negative"):
        seed_everything(-1)


def test_derive_split_seed_is_stable_and_split_specific() -> None:
    assert derive_split_seed(42, "train") == derive_split_seed(42, "train")
    assert derive_split_seed(42, "train") != derive_split_seed(42, "test")
    assert derive_split_seed(43, "train") != derive_split_seed(42, "train")


def test_as_jsonable_converts_numpy_scalars() -> None:
    value = {"a": np.int64(3), "b": [np.float64(1.5)]}
    assert as_jsonable(value) == {"a": 3, "b": [1.5]}
