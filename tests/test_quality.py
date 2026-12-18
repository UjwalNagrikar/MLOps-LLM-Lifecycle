import pytest

from ml_platform.quality import check_quality_gates, score_generation


def test_scores_normalized_exact_match_and_token_f1():
    exact, f1 = score_generation("Hello, world!", "hello world")
    assert exact == 1.0
    assert f1 == 1.0


def test_quality_gates_require_explicit_threshold():
    with pytest.raises(ValueError, match="threshold"):
        check_quality_gates({"sample_count": 1, "token_f1": 1.0}, None)
    with pytest.raises(ValueError, match="sample_count"):
        check_quality_gates({"sample_count": "10", "token_f1": 1.0}, 0.5)


def test_quality_gate_rejects_missing_and_failed_metrics():
    with pytest.raises(ValueError, match="missing"):
        check_quality_gates({"sample_count": 1}, 0.5)
    with pytest.raises(ValueError, match="failed"):
        check_quality_gates({"sample_count": 2, "token_f1": 0.4}, 0.5)


def test_exact_match_gate_is_a_minimum_threshold():
    with pytest.raises(ValueError, match="exact_match"):
        check_quality_gates({"sample_count": 2, "exact_match": 0.3}, None, 0.5)
