"""Packaging and notebook-structure tests."""

from __future__ import annotations

import importlib.util
import json
import re
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_SCRIPT = REPO_ROOT / "scripts" / "package_source.py"
NOTEBOOK = REPO_ROOT / "notebooks" / "kaggle" / "postrl-v3.ipynb"


def load_package_module():
    spec = importlib.util.spec_from_file_location("postrl_package_source", PACKAGE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {PACKAGE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_source_archive_is_deterministic_and_complete(tmp_path: Path) -> None:
    module = load_package_module()
    first = tmp_path / "first.zip"
    second = tmp_path / "second.zip"
    first_report = module.build_archive(REPO_ROOT, first)
    second_report = module.build_archive(REPO_ROOT, second)

    assert first_report["file_count"] > 0
    assert first_report["archive_sha256"] == second_report["archive_sha256"]
    assert first_report["archive_bytes"] == second_report["archive_bytes"]

    with zipfile.ZipFile(first) as archive:
        names = set(archive.namelist())
        manifest = json.loads(archive.read("SOURCE_MANIFEST.json"))
    assert "SOURCE_MANIFEST.json" in names
    assert "src/gridrl/training/sft.py" in names
    assert "src/gridrl/training/launch.py" in names
    assert "src/gridrl/evaluation/sft_evaluation.py" in names
    assert "configs/sft_single_t4.yaml" in names
    assert "configs/sft_dual_t4_v3.yaml" in names
    assert "configs/sft_v3.yaml" in names
    assert "configs/sft_smoke_v3.yaml" in names
    assert "scripts/generate_data.py" in names
    assert "scripts/prepare_sft_data.py" not in names
    assert "docs/MODEL_TRAINING.md" in names
    assert names.isdisjoint({
        "configs/sft_experiment.yaml",
        "configs/sft_dual_t4.yaml",
        "configs/sft.yaml",
        "configs/sft_smoke.yaml",
        "notebooks/kaggle/postrl-v2.ipynb",
        "notebooks/kaggle/voltrl-v1.ipynb",
        "notebooks/kaggle/voltrl_phase3_sft.ipynb",
    })
    assert {name for name in names if name.startswith("notebooks/kaggle/")} == {
        "notebooks/kaggle/postrl-v3.ipynb"
    }
    assert "notebooks/kaggle/postrl-v3.ipynb" in names
    assert "requirements-gridrl-sft.txt" in names
    assert not any("__pycache__" in name for name in names)
    assert not any(name.startswith("data/") for name in names)
    assert not any(name.startswith("results/") for name in names)
    assert manifest["file_count"] == first_report["file_count"]
    assert [entry["path"] for entry in manifest["files"]] == sorted(
        entry["path"] for entry in manifest["files"]
    )


def test_archive_refuses_missing_source_tree(tmp_path: Path) -> None:
    module = load_package_module()
    with pytest.raises(FileNotFoundError):
        module.build_archive(tmp_path, tmp_path / "empty.zip")


def test_notebook_has_required_cells() -> None:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    code_text = "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )
    for required in (
        "distributed_preflight(",
        "require_world_size=2",
        "load_sft_config",
        "ensure_dataset",
        "run_evaluation",
        "launch_distributed_sft",
        "run_comparison",
        "sft_dual_t4_v3.yaml",
        "sft_smoke_v3.yaml",
        "sft_v3.yaml",
        "expected_weights",
        "SMOKE_DATASET_DIR",
        "FULL_DATASET_DIR",
        "RUN_FULL",
        "assert_two_rank_run",
        "FULL_RESUME_FROM_CHECKPOINT",
        "OVERWRITE_EVALUATIONS",
        "postrl_source_v3.zip",
        "dual_smoke_v3",
        "dual_full_v3",
        "class_balanced_per_example_completion_ce",
        "source_fingerprint",
        "runtime_fingerprint",
        "SOURCE_FINGERPRINT",
        "RUNTIME_FINGERPRINT",
        "expected_optimizer_steps",
        "evaluation_artifacts",
        "adapter_sha256",
        "clean_json_rate",
        "strict_task_valid_response_rate",
        "strict_task_valid_examples",
        "text_is_clean",
        "postrl_full_evaluation_report_v3.json",
        "RESET_DATASETS",
        "bitsandbytes==0.50.2",
        "load_split_records(dataset_dir, split)",
        "expected_task_ids",
        "observed_task_ids != expected_task_ids",
        "probe_audit",
        "expected_mode=\"smoke\"",
        "expected_mode=\"full\"",
    ):
        assert required in code_text

    # The smoke launch must precede the optional full launch. The v3 notebook
    # must not patch source/configuration at runtime (the old v2 notebook did).
    assert code_text.index('mode="smoke"') < code_text.index('mode="full"')
    assert "sft_path.write_text" not in code_text
    assert "CONFIG_PATH.write_text" not in code_text
    assert "--no-deps" in code_text
    assert code_text.index("bitsandbytes==0.50.2") < code_text.index("expected_versions")
    assert "torch==2.11.0" not in code_text
    assert "postrl-v2.ipynb" not in code_text
    cell_ids = [cell["id"] for cell in notebook["cells"]]
    assert len(cell_ids) == len(set(cell_ids))
    assert all(re.fullmatch(r"[A-Za-z0-9_-]{1,64}", cell_id) for cell_id in cell_ids)
    launch_cell_count = sum(
        "launch_distributed_sft(" in "".join(cell["source"])
        for cell in notebook["cells"]
    )
    assert launch_cell_count == 2
    assert "ThreadPoolExecutor" not in code_text
    assert all(cell["cell_type"] in {"markdown", "code"} for cell in notebook["cells"])

    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        compile(source, f"{NOTEBOOK.name}:cell-{index}", "exec")
        assert cell["execution_count"] is None
        assert cell["outputs"] == []
