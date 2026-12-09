"""Verify a generated PostRL dataset on disk.

Checks leakage, solver references, target JSON and label consistency.  Run with::

    PYTHONPATH=src python scripts/gridrl/validate_dataset.py --data-dir data/gridrl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gridrl.data.dataset import (
    DATASET_SCHEMA_VERSION,
    PROMPT_VERSION,
    build_target,
    read_jsonl,
    render_prompt,
)
from gridrl.data.leakage import check_leakage
from gridrl.environment.solver import solve


def _references_match(first, second, tolerance: float) -> bool:
    if (
        first.feasible != second.feasible
        or first.status != second.status
        or first.infeasibility_reason != second.infeasibility_reason
    ):
        return False
    if not first.feasible:
        return True
    if (
        first.allocation is None
        or second.allocation is None
        or first.objective_value is None
        or second.objective_value is None
    ):
        return False
    for key in ("solar_mw", "wind_mw", "conventional_mw", "battery_mw"):
        if not math.isclose(
            getattr(first.allocation, key),
            getattr(second.allocation, key),
            rel_tol=tolerance,
            abs_tol=tolerance,
        ):
            return False
    return math.isclose(
        first.objective_value,
        second.objective_value,
        rel_tol=tolerance,
        abs_tol=tolerance,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/gridrl", help="dataset directory")
    args = parser.parse_args(argv)

    directory = Path(args.data_dir)
    metadata_path = directory / "dataset_meta.json"
    if not metadata_path.exists():
        print(f"missing metadata: {metadata_path}")
        return 1
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    tolerance = float(metadata.get("tolerance", 1e-6))
    manifest = metadata.get("manifest")
    if not isinstance(manifest, dict):
        print("missing dataset manifest")
        return 1
    if manifest.get("schema_version") != DATASET_SCHEMA_VERSION:
        print("dataset schema version is stale")
        return 1
    if manifest.get("prompt_version") != PROMPT_VERSION:
        print("dataset prompt version is stale")
        return 1

    records = []
    for line in metadata["splits"]:
        split_path = directory / f"{line}.jsonl"
        if not split_path.exists():
            print(f"missing split file: {split_path}")
            return 1
        entry = manifest.get("split_files", {}).get(line)
        if not isinstance(entry, dict) or entry.get("path") != split_path.name:
            print(f"invalid manifest entry for split: {line}")
            return 1
        digest = hashlib.sha256(split_path.read_bytes()).hexdigest()
        if digest != entry.get("sha256"):
            print(f"split hash mismatch: {line}")
            return 1
        split_records = read_jsonl(split_path)
        if len(split_records) != entry.get("count"):
            print(f"split count mismatch: {line}")
            return 1
        for record in split_records:
            if record.task.split != line:
                print(f"split label mismatch: {record.task.task_id}")
                return 1
            if record.prompt != render_prompt(record.task):
                print(f"prompt mismatch: {record.task.task_id}")
                return 1
            if record.target != build_target(record.task, record.reference):
                print(f"target mismatch: {record.task.task_id}")
                return 1
        records.extend(split_records)

    report = check_leakage(records)
    solver_mismatches = []
    for record in records:
        recomputed = solve(record.task, tolerance)
        if not _references_match(recomputed, record.reference, tolerance):
            solver_mismatches.append(record.task.task_id)

    print(f"records: {len(records)}")
    print(f"leakage audit: {'clean' if report.is_clean else 'FAILED'}")
    print(f"solver reference mismatches: {len(solver_mismatches)}")
    if solver_mismatches:
        print(json.dumps(solver_mismatches[:20], indent=2))

    if not report.is_clean:
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
        return 1
    if solver_mismatches:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
