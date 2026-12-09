"""Phase 3 QLoRA supervised fine-tuning utilities.

Heavy dependencies (``torch``, ``transformers``, ``peft``, ``bitsandbytes``) are
imported lazily inside the functions that need them.  This keeps the CPU test suite
and dataset tooling usable without the GPU training stack installed.
"""

from .config import (
    DataSpec,
    DistributedSpec,
    EvaluationSpec,
    ExperimentSpec,
    LoraSpec,
    ModelSpec,
    QuantizationSpec,
    SFTConfigError,
    SFTExperimentConfig,
    TrainingSpec,
    effective_global_batch_size,
    load_sft_config,
    parse_sft_config,
)
from .prompts import DEFAULT_SYSTEM_PROMPT
from .sft_data import (
    IGNORE_INDEX,
    FilteredExample,
    OverlongSFTExample,
    SFTDataBuild,
    SFTDataCollator,
    SFTDataError,
    SFTDataStats,
    SFTTokenizedExample,
    TokenizedSFTDataset,
    format_sft_example,
    load_split_records,
    prepare_sft_examples,
    render_chat_prompt_ids,
    validate_record_target,
)

__all__ = [
    "DEFAULT_SYSTEM_PROMPT",
    "IGNORE_INDEX",
    "DataSpec",
    "DistributedSpec",
    "EvaluationSpec",
    "ExperimentSpec",
    "FilteredExample",
    "LoraSpec",
    "ModelSpec",
    "OverlongSFTExample",
    "QuantizationSpec",
    "SFTConfigError",
    "SFTDataBuild",
    "SFTDataCollator",
    "SFTDataError",
    "SFTDataStats",
    "SFTExperimentConfig",
    "SFTTokenizedExample",
    "TokenizedSFTDataset",
    "TrainingSpec",
    "effective_global_batch_size",
    "format_sft_example",
    "load_sft_config",
    "load_split_records",
    "parse_sft_config",
    "prepare_sft_examples",
    "render_chat_prompt_ids",
    "validate_record_target",
]
