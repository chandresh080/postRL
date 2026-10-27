"""Synthetic benchmark: replicate runner and summaries."""

import numpy as np

from ope.estimators import dm, dr, ess, ipw, ipw_standard_error, per_sample_terms, snipw, std_error
from ope.simulate import action_scores, policy_probs, reward_error, sample_actions

UNIFORM_N_ITEMS = 34


def uniform_policy(n_items: int) -> np.ndarray:
    """Uniform target policy over n_items actions."""
    return np.full(n_items, 1.0 / n_items)


def run_replicate(
    rng: np.random.Generator,
    n: int,
    temperature_b: float,
    temperature_e: float,
    eta: float = 0.0,
    propensity_sigma: float = 0.0,
    x: np.ndarray | None = None,
) -> dict:
    """Run all estimators on one synthetic bandit replicate.

    Error dials perturb the estimates, never the data: actions come from the true behaviour
    policy, rewards come from the true reward function, and the perturbed estimates q_hat and
    p_hat enter the estimators.

    Args:
        rng: Random generator for actions and perturbations.
        n: Number of units (contexts) in the replicate.
        temperature_b: Behaviour policy inverse temperature.
        temperature_e: Target policy inverse temperature.
        eta: Reward-model error dial; q_hat = clip(q + eta * g, 0, 1).
        propensity_sigma: Propensity error dial; 0 means no error.
        x: Context matrix of shape (n, 5); generated when None.

    Returns:
        Per-estimator values plus diagnostics.
    """
    if x is None:
        x = rng.normal(0.0, 1.0, size=(n, 5))
    pi_b = policy_probs(x, temperature_b)
    pi_e = policy_probs(x, temperature_e)
    p_hat = pi_b
    if propensity_sigma > 0:
        eps = rng.normal(0.0, 1.0, size=pi_b.shape)
        p_hat = np.clip(pi_b * np.exp(propensity_sigma * eps), 1e-6, 1.0)
    a = sample_actions(rng, pi_b)
    q = action_scores(x)
    q_hat = reward_error(x, eta) if eta > 0 else q
    idx = np.arange(n)
    r = q[idx, a]
    w = pi_e[idx, a] / p_hat[idx, a]
    m = np.sum(pi_e * q_hat, axis=1)
    dr_scores = w * (r - m) + m
    return {
        "ipw": ipw(r, w),
        "snipw": snipw(r, w),
        "dm": dm(pi_e * q_hat),
        "dr": dr(r, w, pi_e * q_hat),
        "ess": ess(w),
        "max_weight": float(np.max(w)),
        "weight_cv": float(np.std(w) / np.mean(w)),
        "se_ipw": ipw_standard_error(r, w),
        "se_snipw": std_error(per_sample_terms(r, w)),
        "se_dm": float(np.sqrt(np.sum((m - np.mean(m)) ** 2)) / n),
        "se_dr": float(np.std(dr_scores, ddof=1) / np.sqrt(n)),
    }


def expected_bias(
    x: np.ndarray,
    pi_b: np.ndarray,
    pi_e: np.ndarray,
    q: np.ndarray,
    q_hat: np.ndarray,
    p_hat: np.ndarray,
) -> dict[str, float]:
    """Dudík et al. (2011, 2014) expected signed biases for the error dials.

    Delta = q_hat - q and delta = 1 - p / p_hat; expectations are taken over contexts,
    actions and the perturbation, estimated here by Monte Carlo over the given contexts.

    Args:
        x: Context matrix of shape (n, DIM).
        pi_b: True behaviour policy probabilities, shape (n, n_actions).
        pi_e: Target policy probabilities, shape (n, n_actions).
        q: True reward matrix, shape (n, n_actions).
        q_hat: Perturbed reward-model predictions, shape (n, n_actions).
        p_hat: Perturbed behaviour probabilities used as the weight denominator, shape (n, n_actions).

    Returns:
        Expected signed bias for dm, ipw and dr.
    """
    delta = q_hat - q
    delta_pi = np.sum(pi_e * delta, axis=1)
    ipw_delta = np.sum(pi_e * q * (1.0 - pi_b / p_hat), axis=1)
    dr_delta = np.sum(pi_e * delta * (1.0 - pi_b / p_hat), axis=1)
    return {
        "dm": float(np.mean(delta_pi)),
        "ipw": float(-np.mean(ipw_delta)),
        "dr": float(np.mean(dr_delta)),
    }
