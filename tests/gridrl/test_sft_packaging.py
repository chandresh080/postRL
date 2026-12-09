"""Packaging and notebook-structure tests for Phase 3."""

from __future__ import annotations

import importlib.util
import json
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_SCRIPT = REPO_ROOT / "scripts" / "gridrl" / "package_source.py"
NOTEBOOK = REPO_ROOT / "notebooks" / "kaggle" / "voltrl_phase3_sft.ipynb"


def load_package_module():
    spec = importlib.util.spec_from_file_location("voltrl_package_source", PACKAGE_SCRIPT)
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
    assert "configs/gridrl/sft_experiment.yaml" in names
    assert "configs/gridrl/sft_dual_t4.yaml" in names
    assert "configs/gridrl/sft.yaml" in names
    assert "configs/gridrl/sft_smoke.yaml" in names
    assert "notebooks/kaggle/voltrl_phase3_sft.ipynb" in names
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
        "sft_dual_t4.yaml",
        "RUN_FULL",
        "assert_two_rank_run",
        "FULL_RESUME_FROM_CHECKPOINT",
        "OVERWRITE_EVALUATIONS",
    ):
        assert required in code_text

    # The smoke launch must precede the optional full launch.
    assert code_text.index('mode="smoke"') < code_text.index('mode="full"')
    assert "ThreadPoolExecutor" not in code_text
    assert all(cell["cell_type"] in {"markdown", "code"} for cell in notebook["cells"])

    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        compile(source, f"{NOTEBOOK.name}:cell-{index}", "exec")
        assert cell["execution_count"] is None
        assert cell["outputs"] == []
