"""Generate a deterministic PostRL dataset from a YAML configuration.

Run with::

    PYTHONPATH=src python scripts/gridrl/generate_data.py --config configs/gridrl/smoke.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gridrl.config import GeneratorConfig
from gridrl.data.generate import generate_dataset
from gridrl.data.leakage import check_leakage


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="generator YAML config")
    parser.add_argument("--output-dir", default="data/gridrl", help="dataset output directory")
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="generate and audit without writing JSONL files",
    )
    args = parser.parse_args(argv)

    config = GeneratorConfig.from_yaml(args.config)
    bundle = generate_dataset(config)
    report = check_leakage(bundle.records)

    print(f"generator: {config.version} seed={config.seed}")
    for split_name, summary in bundle.metadata["splits"].items():
        print(
            f"  {split_name}: size={summary['size']} "
            f"feasible={summary['feasible']} infeasible={summary['infeasible']}"
        )
    print(f"leakage audit: {'clean' if report.is_clean else 'FAILED'}")

    if not report.is_clean:
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
        return 1

    if not args.no_write:
        bundle.write(args.output_dir)
        print(f"wrote {len(bundle.records)} records to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
