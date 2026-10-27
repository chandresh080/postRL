"""Run the Phase 4 real-data benchmark: BTS behaviour vs uniform target (smoke)."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ope.config import load_config
from ope.estimators import dm, dr, ess, ipw, ipw_standard_error, per_sample_terms, snipw
from ope.evaluation import uniform_policy
from ope.reward_model import crossfit
from ope.tracking import log_run

BEHAVIOR_LOG = "data/men_bts_10k.csv"
TARGET_LOG = "data/men_random_10k.csv"
N_ITEMS = 34
ESTIMATORS = ("ipw", "snipw", "dm", "dr")


def agrees(est: float, se: float, ref: float, se_ref: float) -> bool:
    """Real-data agreement: within 1.96 * sqrt(se_est^2 + se_ref^2) of the reference."""
    return bool(abs(est - ref) <= 1.96 * np.sqrt(se**2 + se_ref**2))


def run_replicate_real(n: int, behavior_log: str, target_log: str, n_items: int = N_ITEMS, seed: int = 0, k: int = 2) -> dict:
    """One real-data replicate: BTS behaviour, uniform target, agreement with reference."""
    df_b = pd.read_csv(behavior_log)
    df_t = pd.read_csv(target_log)
    ref = float(df_t["click"].mean())
    se_ref = float(np.std(df_t["click"].to_numpy(), ddof=1) / np.sqrt(len(df_t)))
    idx = np.random.default_rng(seed).integers(0, len(df_b), size=n)
    df_sub = df_b.iloc[idx]
    pred = crossfit(df_sub, np.arange(len(df_sub)), k=k, seed=seed, item_ids=list(range(n_items)), n_items=n_items)
    pi_e = uniform_policy(n_items)
    q_pi = pi_e * pred
    r = df_sub["click"].to_numpy().astype(float)
    w = pi_e[df_sub["item_id"].to_numpy().astype(int)] / df_sub["propensity_score"].to_numpy().astype(float)
    m = np.sum(q_pi, axis=1)
    dr_scores = w * (r - m) + m
    estimates = {
        "ipw": ipw(r, w),
        "snipw": snipw(r, w),
        "dm": dm(q_pi),
        "dr": dr(r, w, q_pi),
    }
    ses = {
        "ipw": ipw_standard_error(r, w),
        "dm": float(np.sqrt(np.sum((m - np.mean(m)) ** 2)) / n),
        "dr": float(np.std(dr_scores, ddof=1) / np.sqrt(n)),
        "snipw": float(np.sqrt(np.sum(np.square(per_sample_terms(r, w))))),
    }
    agreement = {k: agrees(v, ses[k], ref, se_ref) for k, v in estimates.items()}
    return {
        "n": n,
        "estimates": estimates,
        "se": ses,
        "agreement": agreement,
        "reference": ref,
        "se_reference": se_ref,
        "ess": ess(w),
        "max_weight": float(np.max(w)),
        "weight_cv": float(np.std(w) / np.mean(w)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=None)
    parser.add_argument("--b", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--behavior-log", default=BEHAVIOR_LOG)
    parser.add_argument("--target-log", default=TARGET_LOG)
    parser.add_argument("--config")
    args = parser.parse_args()
    settings: dict = {}
    if args.config:
        settings = load_config(args.config).get("real_data", {})
    n = args.n if args.n is not None else int(settings.get("n", 200))
    b = args.b if args.b is not None else int(settings.get("b", 20))
    seed = args.seed if args.seed is not None else int(settings.get("seed", 0))
    results = [run_replicate_real(n, args.behavior_log, args.target_log, seed=seed + i) for i in range(b)]
    agreements = {k: float(np.mean([r["agreement"][k] for r in results])) for k in ESTIMATORS}
    estimates_by_key = {k: [r["estimates"][k] for r in results] for k in ESTIMATORS}
    references = [r["reference"] for r in results]
    run_result = {
        "n": n,
        "b": b,
        "seed": seed,
        "estimates": {k: float(np.mean(estimates_by_key[k])) for k in ESTIMATORS},
        "agreements": agreements,
        "biases": {
            k: float(np.mean([est - ref for est, ref in zip(estimates_by_key[k], references)])) for k in ESTIMATORS
        },
        "stds": {k: float(np.std(estimates_by_key[k], ddof=1)) for k in ESTIMATORS},
        "rmes": {
            k: float(np.sqrt(np.mean([(est - ref) ** 2 for est, ref in zip(estimates_by_key[k], references)])))
            for k in ESTIMATORS
        },
        "references": references,
        "ess_mean": float(np.mean([r["ess"] for r in results])),
        "max_weight_mean": float(np.mean([r["max_weight"] for r in results])),
        "weight_cv_mean": float(np.mean([r["weight_cv"] for r in results])),
    }
    log_run(
        config={
            "n": n,
            "b": b,
            "seed": seed,
            "reward_model": "logistic",
            "behavior_log": args.behavior_log,
            "target_log": args.target_log,
        },
        metrics=agreements,
        artifact_paths=[],
        experiment="real_data",
    )
    config_path = Path("results/real_data") / f"run_n{n}_b{b}_s{seed}.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps({**run_result, "agreements": agreements}, indent=2, default=float))
    print(json.dumps(run_result, indent=2, default=float))


if __name__ == "__main__":
    main()
