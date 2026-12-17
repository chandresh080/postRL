"""Generate and audit a deterministic PostRL dataset.

The same command prepares both the base environment and the SFT datasets.

Examples::

    python scripts/generate_data.py --config configs/smoke.yaml
    python scripts/generate_data.py \
        --dataset-config configs/sft_smoke_v3.yaml \
        --dataset-dir data/gridrl/sft_smoke_v3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gridrl.config import GeneratorConfig
from gridrl.data.generate import generate_dataset
from gridrl.data.leakage import check_leakage


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        "--dataset-config",
        dest="config",
        required=True,
        help="dataset generator YAML configuration",
    )
    parser.add_argument(
        "--output-dir",
        "--dataset-dir",
        dest="output_dir",
        default="data/gridrl",
        help="directory for generated split files",
    )
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="generate and audit without writing JSONL files",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="replace an existing complete or partial dataset",
    )
    args = parser.parse_args(argv)

    config = GeneratorConfig.from_yaml(args.config)
    output_dir = Path(args.output_dir)
    split_paths = [output_dir / f"{split}.jsonl" for split in config.splits]
    existing = [path.exists() for path in split_paths]

    if not args.no_write and any(existing) and not args.force:
        if all(existing):
            print(f"dataset already exists under {output_dir}; use --force to regenerate")
            return 0
        print(
            f"partial dataset exists under {output_dir}; "
            "inspect it or use --force to regenerate"
        )
        return 1

    bundle = generate_dataset(config)
    report = check_leakage(bundle.records)
    print(
        json.dumps(
            {
                "generator_version": config.version,
                "seed": config.seed,
                "splits": bundle.metadata["splits"],
                "leakage": report.to_dict(),
            },
            indent=2,
            sort_keys=True,
        )
    )
    if not report.is_clean:
        return 1

    if not args.no_write:
        bundle.write(output_dir)
        print(f"wrote {len(bundle.records)} records to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
