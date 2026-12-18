import pytest

from ml_platform.config import Settings


def test_settings_parse_numeric_threshold_and_drift_profile(monkeypatch):
    monkeypatch.setenv("EVAL_MIN_TOKEN_F1", "0.7")
    monkeypatch.setenv("DRIFT_REFERENCE_BINS", "100,200")
    monkeypatch.setenv("DRIFT_REFERENCE_COUNTS", "10,20,5")

    settings = Settings.from_env()

    assert settings.eval_min_token_f1 == 0.7
    assert settings.drift_reference_bins == (100, 200)
    assert settings.drift_reference_counts == (10, 20, 5)


def test_settings_reject_invalid_threshold(monkeypatch):
    monkeypatch.setenv("EVAL_MIN_EXACT_MATCH", "1.1")

    with pytest.raises(ValueError, match="between 0 and 1"):
        Settings.from_env()
