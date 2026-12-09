"""Torchrun launcher for the PostRL dual-T4 SFT run.

The notebook orchestrates training through this module so process construction,
log streaming, exit-code handling and artefact loading stay out of notebook
cells.  ``torch.distributed.run`` is the module entry point behind ``torchrun``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


class DistributedLaunchError(RuntimeError):
    """Raised when torchrun exits nonzero or produces no completion artefact."""


def _project_root() -> Path:
    # src/gridrl/training/launch.py -> repository root
    return Path(__file__).resolve().parents[3]


def build_torchrun_command(
    *,
    config: str | Path,
    mode: str | None = None,
    project_root: str | Path | None = None,
    dataset_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    resume_from_checkpoint: str | None = None,
    overwrite: bool = False,
    nproc_per_node: int = 2,
    nnodes: int = 1,
    script_path: str | Path | None = None,
) -> list[str]:
    """Build the exact two-process torchrun command used on Kaggle."""
    if nproc_per_node < 1 or nnodes < 1:
        raise DistributedLaunchError("nproc_per_node and nnodes must be positive")
    script = (
        Path(script_path)
        if script_path is not None
        else _project_root() / "scripts" / "gridrl" / "train_sft.py"
    )
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nnodes={nnodes}",
        f"--nproc-per-node={nproc_per_node}",
        str(script),
        "--config",
        str(config),
    ]
    if mode is not None:
        command.extend(["--mode", mode])
    if project_root is not None:
        command.extend(["--project-root", str(project_root)])
    if dataset_dir is not None:
        command.extend(["--dataset-dir", str(dataset_dir)])
    if output_dir is not None:
        command.extend(["--output-dir", str(output_dir)])
    if resume_from_checkpoint is not None:
        command.extend(["--resume-from-checkpoint", str(resume_from_checkpoint)])
    if overwrite:
        command.append("--overwrite")
    return command


def _child_environment() -> dict[str, str]:
    environment = os.environ.copy()
    source_root = str(_project_root() / "src")
    existing = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = (
        source_root if not existing else source_root + os.pathsep + existing
    )
    environment["PYTHONUNBUFFERED"] = "1"
    return environment


def launch_distributed_sft(
    *,
    config: str | Path,
    mode: str | None = None,
    project_root: str | Path | None = None,
    dataset_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    resume_from_checkpoint: str | None = None,
    overwrite: bool = False,
    nproc_per_node: int = 2,
    nnodes: int = 1,
    script_path: str | Path | None = None,
) -> dict[str, Any]:
    """Launch two torchrun workers and return the rank-zero completion record."""
    command = build_torchrun_command(
        config=config,
        mode=mode,
        project_root=project_root,
        dataset_dir=dataset_dir,
        output_dir=output_dir,
        resume_from_checkpoint=resume_from_checkpoint,
        overwrite=overwrite,
        nproc_per_node=nproc_per_node,
        nnodes=nnodes,
        script_path=script_path,
    )
    destination = Path(output_dir) if output_dir is not None else None
    if destination is not None:
        destination.mkdir(parents=True, exist_ok=True)
    log_path = destination / "launch.log" if destination is not None else None

    started = time.perf_counter()
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=_child_environment(),
    )
    assert process.stdout is not None
    log_handle = log_path.open("w", encoding="utf-8") if log_path is not None else None
    try:
        for line in process.stdout:
            print(line, end="")
            if log_handle is not None:
                log_handle.write(line)
    finally:
        process.stdout.close()
        if log_handle is not None:
            log_handle.close()
    returncode = process.wait()
    elapsed = time.perf_counter() - started

    launch_report = {
        "command": command,
        "returncode": returncode,
        "seconds": elapsed,
        "nproc_per_node": nproc_per_node,
        "nnodes": nnodes,
        "log": None if log_path is None else str(log_path),
    }
    if destination is not None:
        (destination / "launch.json").write_text(
            json.dumps(launch_report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    if returncode != 0:
        raise DistributedLaunchError(
            f"torchrun exited with code {returncode}; see the streamed log above"
        )

    completion = destination / "run_complete.json" if destination is not None else None
    if completion is None or not completion.exists():
        raise DistributedLaunchError(
            "torchrun exited successfully but rank zero produced no run_complete.json"
        )
    return json.loads(completion.read_text(encoding="utf-8"))
