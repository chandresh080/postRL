"""Run the PostRL QLoRA supervised fine-tuning pipeline.

Single-GPU fallback::

    python scripts/gridrl/train_sft.py \
        --config configs/gridrl/sft_single_t4.yaml \
        --mode smoke \
        --project-root /kaggle/working/postrl_src

Dual-T4 DDP (launched by torchrun)::

    torchrun --standalone --nnodes=1 --nproc-per-node=2 \
        scripts/gridrl/train_sft.py \
        --config configs/gridrl/sft_dual_t4_v3.yaml \
        --mode smoke \
        --dataset-dir /kaggle/working/postrl_data/smoke \
        --output-dir /kaggle/working/postrl_artifacts/smoke

The script refuses to run without CUDA and without the hardware required by the
selected configuration.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gridrl.training.modeling import DependencyError, DistributedContext, HardwareError
from gridrl.training.sft import SFTError, run_sft


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="SFT experiment YAML")
    parser.add_argument("--mode", choices=["smoke", "full"], default=None)
    parser.add_argument("--project-root", default=None)
    parser.add_argument("--dataset-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help="null, 'auto', or an explicit checkpoint path",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--regenerate-dataset",
        action="store_true",
        help="rebuild the complete dataset instead of reusing the existing manifest",
    )
    parser.add_argument(
        "--local-rank",
        type=int,
        default=None,
        help="accepted for torch.distributed.launch compatibility",
    )
    args = parser.parse_args(argv)

    try:
        result = run_sft(
            args.config,
            mode=args.mode,
            project_root=args.project_root,
            dataset_dir=args.dataset_dir,
            output_dir=args.output_dir,
            resume_from_checkpoint=args.resume_from_checkpoint,
            overwrite=args.overwrite,
            regenerate_dataset=args.regenerate_dataset,
        )
    except (DependencyError, HardwareError, SFTError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    context = DistributedContext.from_env()
    if not context.is_main_process:
        return 0

    summary = {
        "status": result["status"],
        "mode": result["mode"],
        "model": result["model"],
        "hardware": result["hardware"],
        "distributed": result["distributed"],
        "data": result["data"],
        "lora": result["lora"],
        "training": {
            "seconds": result["training"]["seconds"],
            "metrics": result["training"]["metrics"],
            "validation_metrics": result["training"]["validation_metrics"],
            "gradient_audit": result["training"]["gradient_audit"],
            "parameter_delta": result["training"]["parameter_delta"],
        },
        "adapter": result["adapter"],
        "vram": result["vram"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
