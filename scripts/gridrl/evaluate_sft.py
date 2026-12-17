"""Evaluate a base or SFT model on PostRL test and out-of-distribution splits.

Base model::

    python scripts/gridrl/evaluate_sft.py \
        --config configs/gridrl/sft_dual_t4_v3.yaml --mode smoke \
        --label base --project-root /kaggle/working/postrl_src

SFT adapter::

    python scripts/gridrl/evaluate_sft.py \
        --config configs/gridrl/sft_dual_t4_v3.yaml --mode smoke \
        --label sft --adapter-dir /kaggle/working/postrl_artifacts/dual_smoke_v3/adapter \
        --project-root /kaggle/working/postrl_src
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gridrl.evaluation.sft_evaluation import EvaluationError, run_evaluation
from gridrl.training.modeling import DependencyError, HardwareError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="SFT experiment YAML")
    parser.add_argument("--mode", choices=["smoke", "full"], default=None)
    parser.add_argument("--label", required=True, help="e.g. base or sft")
    parser.add_argument("--adapter-dir", default=None)
    parser.add_argument("--project-root", default=None)
    parser.add_argument("--dataset-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument(
        "--splits",
        nargs="+",
        default=None,
        help="splits to evaluate (default: configured test and ood_test)",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    try:
        result = run_evaluation(
            args.config,
            model_label=args.label,
            mode=args.mode,
            adapter_dir=args.adapter_dir,
            project_root=args.project_root,
            dataset_dir=args.dataset_dir,
            output_dir=args.output_dir,
            splits=None if args.splits is None else tuple(args.splits),
            gpu_index=args.gpu_index,
            overwrite=args.overwrite,
        )
    except (DependencyError, HardwareError, EvaluationError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
