"""Run the Phase 3 synthetic benchmark grid and write per-cell results."""

import argparse
import csv
import json
from functools import cache
from pathlib import Path

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

from ope.config import load_config
from ope.evaluation import run_replicate
from ope.simulate import action_scores, policy_probs
from ope.tracking import log_run

OVERLAYS = [0.25, 1.0, 4.0]
ETAS = [0.0, 0.1, 0.2]
SIGMAS = [0.0, 0.5]
N_VALUES = [500, 1000, 5000, 20000]
B = 1000
# Randomized Sobol integration gives an independent, high-precision reference value. Each
# scramble uses 2**18 Gaussian contexts; uncertainty is estimated across independent scrambles.
REFERENCE_QMC_POWER = 18
REFERENCE_QMC_SCRAMBLES = 12
REFERENCE_QMC_SEED = 20261028
# Preserve the established seed-0 replicate stream, which historically followed this many
# reference-context draws from the same generator. The reference itself is now independent QMC.
LEGACY_REFERENCE_DRAWS = 2_000_000
ESTIMATORS = ("ipw", "snipw", "dm", "dr")
RESULTS_DIR = Path("results/synthetic")


@cache
def reference_value(temperature: float) -> tuple[float, float]:
    """Estimate the population value by replicated randomized Sobol integration."""
    scramble_means = []
    for i in range(REFERENCE_QMC_SCRAMBLES):
        sampler = qmc.Sobol(
            d=5,
            scramble=True,
            seed=REFERENCE_QMC_SEED + i,
        )
        uniforms = sampler.random_base2(m=REFERENCE_QMC_POWER)
        contexts = ndtri(np.clip(uniforms, 1e-15, 1.0 - 1e-15))
        q = action_scores(contexts)
        pi = policy_probs(contexts, temperature)
        values = np.sum(pi * q, axis=1)
        scramble_means.append(float(np.mean(values)))
    return (
        float(np.mean(scramble_means)),
        float(np.std(scramble_means, ddof=1) / np.sqrt(len(scramble_means))),
    )


def _ess_bins(ess_vals: list[float], ests: dict, ses: dict, v_true: float) -> dict:
    """Group replicates into ESS quartiles and summarize coverage and rmse per bin."""
    n = len(ess_vals)
    if n == 0:
        return {}
    order = sorted(range(n), key=lambda i: ess_vals[i])
    groups: list[list[int]] = [[], [], [], []]
    for rank, i in enumerate(order):
        groups[min(int(rank * 4 / n), 3)].append(i)
    bins: dict[str, dict] = {}
    for b, members in enumerate(groups):
        if not members:
            continue
        bins[f"ess_bin_{b}"] = {
            "ess_mean": float(np.mean([ess_vals[i] for i in members])),
            "rmse": {
                k: float(np.sqrt(np.mean((np.array(ests[k], dtype=float)[members] - v_true) ** 2)))
                for k in ESTIMATORS
            },
            "coverage": {
                k: float(
                    np.mean(
                        [
                            abs(float(ests[k][i]) - v_true) <= 1.96 * float(ses[k][i])
                            for i in members
                        ]
                    )
                )
                for k in ESTIMATORS
            },
        }
    return bins


def run_cell(n: int, b: int, seed: int, temp_b: float, temp_e: float, eta: float, sigma: float) -> dict:
    """Run one synthetic benchmark cell and summarise it against the true value."""
    rng = np.random.default_rng(seed)
    # Keep historical replicate draws stable while using independent QMC for the reference.
    rng.normal(0.0, 1.0, size=(LEGACY_REFERENCE_DRAWS, 5))
    v_true, v_true_se = reference_value(temp_e)
    ests = {k: [] for k in ESTIMATORS}
    ses = {k: [] for k in ESTIMATORS}
    ess_vals = []
    max_w_vals = []
    cv_vals = []
    for _ in range(b):
        x = rng.normal(0.0, 1.0, size=(n, 5))
        res = run_replicate(
            rng,
            n,
            temperature_b=temp_b,
            temperature_e=temp_e,
            eta=eta,
            propensity_sigma=sigma,
            x=x,
        )
        for k in ESTIMATORS:
            ests[k].append(res[k])
            ses[k].append(res["se_" + k])
        ess_vals.append(res["ess"])
        max_w_vals.append(res["max_weight"])
        cv_vals.append(res["weight_cv"])
    summaries = {}
    for k in ESTIMATORS:
        arr = np.array(ests[k])
        se_arr = np.array(ses[k])
        summaries[k] = {
            "bias": float(np.mean(arr - v_true)),
            "std": float(np.std(arr)),
            "rmse": float(np.sqrt(np.mean((arr - v_true) ** 2))),
            "coverage": float(np.mean(np.abs(arr - v_true) <= 1.96 * se_arr)),
            "se_coverage": float(np.sqrt(0.95 * 0.05 / b)),
        }
    return {
        "n": n,
        "b": b,
        "seed": seed,
        "temp_b": temp_b,
        "temp_e": temp_e,
        "eta": eta,
        "sigma": sigma,
        "v_true": v_true,
        "v_true_se": float(v_true_se),
        "reference_method": "randomized Sobol; 12 scrambles x 2^18 contexts",
        "reference_seed": REFERENCE_QMC_SEED,
        "summaries": summaries,
        "ess_mean": float(np.mean(ess_vals)),
        "max_weight_mean": float(np.mean(max_w_vals)),
        "weight_cv_mean": float(np.mean(cv_vals)),
        "bins": _ess_bins(ess_vals, ests, ses, v_true),
    }


def write_outputs(result: dict, cell_key: str) -> Path:
    """Write one cell result as JSON and estimator summaries as CSV."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = RESULTS_DIR / f"{cell_key}.json"
    json_path.write_text(json.dumps(result, indent=2, default=float))
    csv_path = RESULTS_DIR / f"{cell_key}.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["estimator", "bias", "std", "rmse", "coverage"])
        for k in ESTIMATORS:
            s = result["summaries"][k]
            w.writerow([k, s["bias"], s["std"], s["rmse"], s["coverage"]])
    return csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=None)
    parser.add_argument("--b", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--temp-b", type=float, default=None)
    parser.add_argument("--temp-e", type=float, default=None)
    parser.add_argument("--eta", type=float, default=None)
    parser.add_argument("--sigma", type=float, default=None)
    parser.add_argument("--config")
    args = parser.parse_args()
    settings: dict = {}
    if args.config:
        settings = load_config(args.config).get("synthetic", {})
    n = args.n if args.n is not None else int(settings.get("n", 5000))
    b = args.b if args.b is not None else int(settings.get("b", B))
    seed = args.seed if args.seed is not None else int(settings.get("seed", 0))
    temp_b = args.temp_b if args.temp_b is not None else float(settings.get("temp_b", 1.0))
    temp_e = args.temp_e if args.temp_e is not None else float(settings.get("temp_e", 1.0))
    eta = args.eta if args.eta is not None else float(settings.get("eta", 0.0))
    sigma = args.sigma if args.sigma is not None else float(settings.get("sigma", 0.0))
    result = run_cell(n, b, seed, temp_b, temp_e, eta, sigma)
    cell_key = f"{temp_e}_{eta}_{sigma}_{n}"
    csv_path = write_outputs(result, cell_key)
    best = min(ESTIMATORS, key=lambda k: result["summaries"][k]["rmse"])
    log_run(
        config={
            "n": n,
            "b": b,
            "seed": seed,
            "temp_b": temp_b,
            "temp_e": temp_e,
            "eta": eta,
            "sigma": sigma,
        },
        metrics={"rmse": result["summaries"][best]["rmse"], "coverage": result["summaries"][best]["coverage"]},
        artifact_paths=[str(csv_path)],
        experiment="synthetic",
    )
    print(json.dumps(result, indent=2, default=float))


if __name__ == "__main__":
    main()
