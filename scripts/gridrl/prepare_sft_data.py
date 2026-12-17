"""Generate and audit the QLoRA SFT dataset without loading a model.

Example::

    python scripts/gridrl/prepare_sft_data.py \
        --dataset-config configs/gridrl/sft_smoke_v3.yaml \
        --dataset-dir /kaggle/working/postrl_data/sft_smoke_v3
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
    parser.add_argument("--dataset-config", required=True)
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument(
        "--force",
        action="store_true",
        help="regenerate even if split files already exist",
    )
    args = parser.parse_args(argv)

    dataset_dir = Path(args.dataset_dir)
    config = GeneratorConfig.from_yaml(args.dataset_config)
    existing = all(
        (dataset_dir / f"{split}.jsonl").exists() for split in config.splits
    )
    if existing and not args.force:
        print(f"dataset already exists under {dataset_dir}; use --force to regenerate")
        return 0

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
    bundle.write(dataset_dir)
    print(f"wrote {len(bundle.records)} records to {dataset_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
