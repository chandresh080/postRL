"""Build a base-vs-SFT comparison from two evaluation directories.

Example::

    python scripts/gridrl/compare_sft.py \
        --base-dir /kaggle/working/voltrl_artifacts/smoke/evaluation/base \
        --sft-dir /kaggle/working/voltrl_artifacts/smoke/evaluation/sft \
        --output /kaggle/working/voltrl_artifacts/smoke/evaluation/comparison.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gridrl.evaluation.sft_evaluation import EvaluationError, run_comparison


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", required=True)
    parser.add_argument("--sft-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--splits", nargs="+", default=["test", "ood_test"])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    try:
        result = run_comparison(
            args.base_dir,
            args.sft_dir,
            output_path=args.output,
            splits=tuple(args.splits),
            overwrite=args.overwrite,
        )
    except EvaluationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
