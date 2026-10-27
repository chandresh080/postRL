"""Tests for the Phase 4 real-data runner summary and agreement rule."""

import numpy as np

from experiments.run_real_data import agrees, run_replicate_real


def test_agrees_uses_combined_standard_error() -> None:
    """Agreement is |est - ref| <= 1.96 * sqrt(se_est^2 + se_ref^2)."""
    ref = 0.005
    se_ref = 0.002
    est = ref + 1.96 * np.sqrt(0.001**2 + se_ref**2)
    assert agrees(est, 0.001, ref, se_ref) is True
    est_out = ref + 1.96 * np.sqrt(0.001**2 + se_ref**2) + 1e-9
    assert agrees(est_out, 0.001, ref, se_ref) is False


def test_run_replicate_real_returns_finite_summary(tmp_path) -> None:
    behavior = tmp_path / "bts.csv"
    target = tmp_path / "random.csv"
    behavior.write_text(
        "timestamp,item_id,position,click,propensity_score,user_feature_0,user_feature_1,user_feature_2,user_feature_3\n"
        + "".join(
            f"2019-11-2{i}-1{i:02d} 00:00:00,{i % 34},{1 + i % 3},{(i * 7) % 11 == 0},{0.05:.6f},u{i % 5},u{i % 4},u{i % 3},u{i % 2}\n"
            for i in range(50)
        )
    )
    target.write_text(
        "timestamp,item_id,position,click,propensity_score,user_feature_0,user_feature_1,user_feature_2,user_feature_3\n"
        + "".join(
            f"2019-11-2{i}-2{i:02d} 00:00:00,{i % 34},{1 + i % 3},0,0.05,u{i % 5},u{i % 4},u{i % 3},u{i % 2}\n"
            for i in range(50)
        )
    )
    res = run_replicate_real(10, str(behavior), str(target), n_items=34, seed=0)
    for k in ("ipw", "snipw", "dm", "dr"):
        assert np.isfinite(res["estimates"][k])
        assert np.isfinite(res["se"][k])
    assert set(res["agreement"]) == {"ipw", "snipw", "dm", "dr"}
    assert 0.0 <= res["ess"] <= 10.0
