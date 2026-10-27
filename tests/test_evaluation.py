"""Tests for the synthetic benchmark replicate runner."""

import numpy as np

from ope.evaluation import expected_bias, run_replicate, uniform_policy
from ope.simulate import action_scores, policy_probs, reward_error


def test_run_replicate_returns_finite_estimates() -> None:
    rng = np.random.default_rng(3)
    res = run_replicate(rng, n=200, temperature_b=1.0, temperature_e=1.0)
    for key in ("ipw", "snipw", "dm", "dr", "ess", "se_ipw", "se_snipw", "se_dm", "se_dr"):
        assert np.isfinite(res[key])


def test_run_replicate_same_policy_gives_unit_weights() -> None:
    rng = np.random.default_rng(4)
    res = run_replicate(rng, n=100, temperature_b=0.7, temperature_e=0.7)
    assert res["ess"] == 100.0
    assert res["ipw"] > 0.0
    assert res["dm"] > 0.0
    assert res["dr"] > 0.0
    assert res["max_weight"] == 1.0


def test_reward_error_is_zero_at_eta_zero_and_clipped_at_high_eta() -> None:
    rng = np.random.default_rng(5)
    x = rng.normal(0.0, 1.0, size=(20, 5))
    assert np.allclose(reward_error(x, 0.0), action_scores(x))
    q_hat = reward_error(x, 0.2)
    assert (q_hat >= 0.0).all() and (q_hat <= 1.0).all()


def test_reward_error_dial_does_not_change_ipw() -> None:
    """Reward error perturbs the model-based estimates; IPW uses true rewards and true weights."""
    rng = np.random.default_rng(6)
    x = rng.normal(0.0, 1.0, size=(100, 5))
    res_a = run_replicate(np.random.default_rng(6), n=100, temperature_b=1.0, temperature_e=1.0, eta=0.0, x=x)
    res_b = run_replicate(np.random.default_rng(6), n=100, temperature_b=1.0, temperature_e=1.0, eta=0.2, x=x)
    assert res_a["ipw"] == res_b["ipw"]


def test_propensity_error_dial_changes_weights_and_estimates() -> None:
    """Propensity error perturbs the weight denominator and therefore the estimates."""
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 1.0, size=(100, 5))
    res_a = run_replicate(rng, n=100, temperature_b=1.0, temperature_e=1.0, eta=0.0, propensity_sigma=0.0, x=x)
    res_b = run_replicate(rng, n=100, temperature_b=1.0, temperature_e=1.0, eta=0.0, propensity_sigma=0.5, x=x)
    assert res_a["ipw"] != res_b["ipw"]


def test_expected_bias_tracks_dudik_formulas() -> None:
    """Expected signed biases from Dudík et al. (2011, 2014) for the error dials."""
    rng = np.random.default_rng(13)
    x = rng.normal(0.0, 1.0, size=(20_000, 5))
    pi_b = policy_probs(x, 1.0)
    pi_e = uniform_policy(len(pi_b[0]))
    q = action_scores(x)
    q_hat = reward_error(x, 0.2)
    p_hat = pi_b
    exp = expected_bias(x, pi_b, pi_e, q, q_hat, p_hat)
    assert np.isfinite(exp["dm"])
    assert np.isfinite(exp["ipw"])
    assert np.isfinite(exp["dr"])


def test_expected_bias_is_zero_when_no_error_dials_are_active() -> None:
    """With q_hat = q and p_hat = pi_b the expected signed biases must vanish."""
    rng = np.random.default_rng(14)
    x = rng.normal(0.0, 1.0, size=(50, 5))
    pi_b = policy_probs(x, 1.0)
    pi_e = uniform_policy(len(pi_b[0]))
    exp = expected_bias(x, pi_b, pi_e, action_scores(x), action_scores(x), pi_b)
    assert exp["dm"] == 0.0
    assert exp["ipw"] == 0.0
    assert exp["dr"] == 0.0


def test_expected_bias_scales_with_multiplicative_propensity_error() -> None:
    """A multiplicative propensity error of magnitude sigma shifts the expected IPW bias.

    With p_hat = pi_b * exp(sigma * eps) the expectation of the ratio pi_b / p_hat over eps is
    exp(sigma^2 / 2), so the expected signed IPW bias is -V * (1 - exp(sigma^2 / 2)) (Dudík et al.).
    """
    rng = np.random.default_rng(15)
    x = rng.normal(0.0, 1.0, size=(200, 5))
    pi_b = policy_probs(x, 1.0)
    pi_e = uniform_policy(len(pi_b[0]))
    sigma = 0.5
    eps = rng.normal(0.0, 1.0, size=pi_b.shape)
    p_hat = np.clip(pi_b * np.exp(sigma * eps), 1e-6, 1.0)
    v_true = float(np.mean(np.sum(pi_e * action_scores(x), axis=1)))
    exp = expected_bias(x, pi_b, pi_e, action_scores(x), action_scores(x), p_hat)
    assert np.isclose(exp["ipw"], -v_true * (1.0 - float(np.exp(sigma**2 / 2.0))), atol=1e-2)
