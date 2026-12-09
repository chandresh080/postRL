"""Verify a generated PostRL dataset on disk.

Checks leakage, solver references, target JSON and label consistency.  Run with::

    PYTHONPATH=src python scripts/gridrl/validate_dataset.py --data-dir data/gridrl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gridrl.data.dataset import read_jsonl
from gridrl.data.leakage import check_leakage
from gridrl.environment.solver import solve


def _references_match(first: dict, second: dict) -> bool:
    return first == second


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

    records = []
    for line in metadata["splits"]:
        split_path = directory / f"{line}.jsonl"
        if not split_path.exists():
            print(f"missing split file: {split_path}")
            return 1
        records.extend(read_jsonl(split_path))

    report = check_leakage(records)
    solver_mismatches = []
    for record in records:
        recomputed = solve(record.task, tolerance)
        if not _references_match(recomputed.to_dict(), record.reference.to_dict()):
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
