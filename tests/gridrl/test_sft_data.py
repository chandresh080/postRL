"""Completion-only masking, filtering and batching tests for Phase 3 SFT data."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from gridrl.config import GeneratorConfig
from gridrl.data.dataset import write_jsonl
from gridrl.data.generate import generate_dataset
from gridrl.training.config import DataSpec
from gridrl.training.sft_data import (
    IGNORE_INDEX,
    SFTDataError,
    SFTTokenizedExample,
    _ensure_eos,
    _normalise_token_ids,
    _pad_batch,
    format_sft_example,
    load_split_records,
    prepare_sft_examples,
)


class FakeTokenizer:
    """Deterministic chat tokenizer whose prompt IDs are a prefix of full IDs."""

    eos_token_id = 2
    pad_token_id = 0
    IM_START = 3
    IM_END = 2
    ROLE_SEP = 4

    def _encode(self, text: str) -> list[int]:
        chunks = [text[index : index + 8] for index in range(0, len(text), 8)]
        return [10 + (sum(map(ord, chunk)) % 500) for chunk in chunks] or [1]

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = True,
        add_generation_prompt: bool = False,
        return_dict: bool = False,
    ) -> list[int]:
        del tokenize, return_dict
        ids: list[int] = []
        for message in messages:
            ids.append(self.IM_START)
            ids.extend(self._encode(message["role"]))
            ids.append(self.ROLE_SEP)
            ids.extend(self._encode(message["content"]))
            ids.append(self.IM_END)
        if add_generation_prompt:
            ids.append(self.IM_START)
            ids.extend(self._encode("assistant"))
            ids.append(self.ROLE_SEP)
        return ids


class PromptExpandingTokenizer(FakeTokenizer):
    """Simulate long tokenisation without altering canonical dataset records."""

    def __init__(self, expanded_prompts: set[str]) -> None:
        self.expanded_prompts = expanded_prompts

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = True,
        add_generation_prompt: bool = False,
        return_dict: bool = False,
    ) -> list[int]:
        expanded_messages = []
        for message in messages:
            value = message["content"]
            if message["role"] == "user" and value in self.expanded_prompts:
                value += "x" * 4000
            expanded_messages.append({**message, "content": value})
        return super().apply_chat_template(
            expanded_messages,
            tokenize=tokenize,
            add_generation_prompt=add_generation_prompt,
            return_dict=return_dict,
        )


class PrefixBreakingTokenizer(FakeTokenizer):
    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, return_dict=False):
        ids = super().apply_chat_template(
            messages,
            tokenize=tokenize,
            add_generation_prompt=add_generation_prompt,
            return_dict=return_dict,
        )
        if not add_generation_prompt:
            ids[0] = 999
        return ids


@pytest.fixture(scope="module")
def bundle():
    return generate_dataset(GeneratorConfig.from_yaml("configs/gridrl/sft_smoke_v3.yaml"))


@pytest.fixture
def tokenizer() -> FakeTokenizer:
    return FakeTokenizer()


def test_completion_only_masking(bundle, tokenizer: FakeTokenizer) -> None:
    record = next(record for record in bundle.splits["train"] if record.reference.feasible)
    example = format_sft_example(tokenizer, record, DataSpec())

    assert example.target == record.target
    assert example.prompt_tokens == len(example.input_ids) - example.completion_tokens
    assert all(label == IGNORE_INDEX for label in example.labels[: example.prompt_tokens])
    assert all(label != IGNORE_INDEX for label in example.labels[example.prompt_tokens :])
    assert all(mask == 1 for mask in example.attention_mask)
    assert example.labels[example.prompt_tokens :] == example.input_ids[example.prompt_tokens :]



def test_prompt_and_targets_are_decision_first_and_neutral(bundle) -> None:
    feasible = next(record for record in bundle.splits["train"] if record.reference.feasible)
    infeasible = next(record for record in bundle.splits["train"] if not record.reference.feasible)
    assert feasible.target.startswith('{"feasible":true,"reason":null,"allocation":')
    assert infeasible.target.startswith('{"feasible":false,"reason":')
    assert '"feasible": true' not in feasible.prompt
    assert '"feasible": true' not in infeasible.prompt
    assert "Capacity margin (total capacity minus demand)" in infeasible.prompt
    assert "feasibility-first procedure" in infeasible.prompt


def test_prompt_must_be_a_prefix_of_full_chat(bundle) -> None:
    record = next(record for record in bundle.splits["train"] if record.reference.feasible)
    with pytest.raises(SFTDataError, match="not a prefix"):
        format_sft_example(PrefixBreakingTokenizer(), record, DataSpec())


def test_generated_records_have_valid_targets(bundle) -> None:
    build = prepare_sft_examples(
        list(bundle.splits["train"][:5]), FakeTokenizer(), DataSpec()
    )
    assert build.stats.kept == 5
    assert build.stats.filtered == 0
    assert build.stats.feasible_count + build.stats.infeasible_count == 5
    for record, example in zip(bundle.splits["train"][:5], build.examples):
        assert example.target == record.target


def test_invalid_target_is_rejected(bundle, tokenizer: FakeTokenizer) -> None:
    record = next(record for record in bundle.splits["train"] if record.reference.feasible)
    broken = replace(
        record,
        target=json.dumps(
            {"feasible": False, "reason": "unknown", "allocation": None},
            sort_keys=True,
            separators=(",", ":"),
        ),
    )
    with pytest.raises(SFTDataError, match="canonical reference target"):
        prepare_sft_examples([broken], tokenizer, DataSpec())


def test_overlong_examples_are_filtered_not_truncated(bundle, tokenizer: FakeTokenizer) -> None:
    records = list(bundle.splits["train"][:4])
    expanded_tokenizer = PromptExpandingTokenizer({records[0].prompt})
    build = prepare_sft_examples(
        records,
        expanded_tokenizer,
        DataSpec(max_filtered_fraction=0.5),
    )
    assert len(build.examples) == 3
    assert len(build.filtered) == 1
    assert build.filtered[0].reason == "prompt_over_budget"
    for record, example in zip(records[1:], build.examples):
        assert example.target == record.target


def test_all_filtered_examples_are_rejected(bundle, tokenizer: FakeTokenizer) -> None:
    records = list(bundle.splits["train"][:3])
    expanded_tokenizer = PromptExpandingTokenizer({record.prompt for record in records})
    with pytest.raises(SFTDataError, match="all examples were filtered"):
        prepare_sft_examples(
            records,
            expanded_tokenizer,
            DataSpec(max_filtered_fraction=1.0),
        )


def test_filtered_fraction_limit_is_enforced(bundle, tokenizer: FakeTokenizer) -> None:
    records = list(bundle.splits["train"][:4])
    expanded_tokenizer = PromptExpandingTokenizer({records[0].prompt})
    with pytest.raises(SFTDataError, match="filtered fraction"):
        prepare_sft_examples(
            records,
            expanded_tokenizer,
            DataSpec(max_filtered_fraction=0.1),
        )


def test_load_split_records_validates_split(bundle, tmp_path: Path) -> None:
    bundle.write(tmp_path)
    records = load_split_records(tmp_path, "train")
    assert len(records) == 32
    write_jsonl(tmp_path / "test.jsonl", [records[0]])
    with pytest.raises(SFTDataError, match="hash does not match its manifest"):
        load_split_records(tmp_path, "test")


def test_ensure_dataset_writes_and_checks_manifest(tmp_path: Path) -> None:
    from gridrl.training.sft import SFTError, ensure_dataset

    config_path = Path("configs/gridrl/sft_smoke_v3.yaml")
    dataset_dir = tmp_path / "dataset"
    first = ensure_dataset(config_path, dataset_dir)
    assert first["generated"] is True
    assert first["manifest"]["prompt_version"] == "dispatch-feasibility-first-v3"

    second = ensure_dataset(config_path, dataset_dir)
    assert second["generated"] is False
    assert second["manifest"] == first["manifest"]

    split_path = dataset_dir / "train.jsonl"
    split_path.write_text(
        split_path.read_text(encoding="utf-8") + "\\n", encoding="utf-8"
    )
    with pytest.raises(SFTError, match="hash does not match"):
        ensure_dataset(config_path, dataset_dir)

    rebuilt = ensure_dataset(config_path, dataset_dir, regenerate=True)
    assert rebuilt["generated"] is True


def test_load_split_records_missing_file(tmp_path: Path) -> None:
    with pytest.raises(SFTDataError, match="missing dataset split"):
        load_split_records(tmp_path, "train")


def test_pad_batch_masks_padding_and_alignment() -> None:
    features = [
        {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1], "labels": [-100, -100, 5]},
        {"input_ids": [4, 5], "attention_mask": [1, 1], "labels": [-100, 6]},
    ]
    batch = _pad_batch(features, pad_token_id=0, pad_to_multiple_of=8)
    assert len(batch["input_ids"][0]) == 8
    assert batch["input_ids"][0] == [1, 2, 3, 0, 0, 0, 0, 0]
    assert batch["attention_mask"][0] == [1, 1, 1, 0, 0, 0, 0, 0]
    assert batch["labels"][0] == [-100, -100, 5, -100, -100, -100, -100, -100]
    assert batch["labels"][1] == [-100, 6, -100, -100, -100, -100, -100, -100]


def test_collator_returns_torch_tensors(bundle) -> None:
    torch = pytest.importorskip("torch")
    from gridrl.training.sft_data import SFTDataCollator

    collator = SFTDataCollator(FakeTokenizer(), pad_to_multiple_of=8)
    examples = [
        format_sft_example(FakeTokenizer(), bundle.splits["train"][0], DataSpec()),
        format_sft_example(FakeTokenizer(), bundle.splits["train"][-1], DataSpec()),
    ]
    batch = collator([example.to_dataset_row() for example in examples])
    assert set(batch) == {"input_ids", "attention_mask", "labels", "example_feasible"}
    assert all(isinstance(value, torch.Tensor) for value in batch.values())
    assert batch["labels"][0, -1].item() == IGNORE_INDEX
    assert batch["example_feasible"].tolist() == [True, False]


def test_ensure_eos_appends_only_when_missing() -> None:
    assert _ensure_eos([1, 2, 3], 9) == [1, 2, 3, 9]
    assert _ensure_eos([1, 9], 9) == [1, 9]
    assert _ensure_eos([1, 2], None) == [1, 2]


def test_normalise_token_ids_accepts_supported_shapes() -> None:
    assert _normalise_token_ids({"input_ids": [1, 2]}) == [1, 2]
    assert _normalise_token_ids([[3, 4]]) == [3, 4]

    class TensorLike:
        def tolist(self) -> list[int]:
            return [5, 6]

    assert _normalise_token_ids(TensorLike()) == [5, 6]
    with pytest.raises(SFTDataError):
        _normalise_token_ids([])


def test_tokenized_example_rejects_unmasked_prompt() -> None:
    with pytest.raises(SFTDataError, match="prompt tokens must be masked"):
        SFTTokenizedExample(
            task_id="x",
            prompt="p",
            target="t",
            input_ids=(1, 2, 3),
            attention_mask=(1, 1, 1),
            labels=(1, 2, 3),
            prompt_tokens=1,
            completion_tokens=2,
            max_seq_length=8,
        )
