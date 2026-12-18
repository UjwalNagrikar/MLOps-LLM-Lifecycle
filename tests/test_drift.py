import pytest

from ml_platform.drift import population_stability_index


def test_identical_distributions_have_zero_psi():
    assert population_stability_index([10, 20], [10, 20]) == pytest.approx(0.0)


def test_psi_rejects_invalid_histograms():
    with pytest.raises(ValueError, match="same"):
        population_stability_index([1], [1, 2])
    with pytest.raises(ValueError, match="negative"):
        population_stability_index([1, -1], [1, 2])
