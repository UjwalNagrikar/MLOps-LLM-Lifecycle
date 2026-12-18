"""Privacy-preserving PSI calculation for approximate prompt-size distributions."""

from __future__ import annotations

import math
from collections.abc import Sequence


def population_stability_index(
    reference_counts: Sequence[int], observed_counts: Sequence[int], epsilon: float = 1e-6
) -> float:
    if len(reference_counts) != len(observed_counts) or not reference_counts:
        raise ValueError("reference and observed histograms must have the same non-zero number of bins")
    if any(value < 0 for value in (*reference_counts, *observed_counts)):
        raise ValueError("histogram counts cannot be negative")
    reference_total, observed_total = sum(reference_counts), sum(observed_counts)
    if reference_total == 0 or observed_total == 0:
        raise ValueError("histograms must each contain at least one observation")
    score = 0.0
    for reference, observed in zip(reference_counts, observed_counts):
        expected_share = max(reference / reference_total, epsilon)
        actual_share = max(observed / observed_total, epsilon)
        score += (actual_share - expected_share) * math.log(actual_share / expected_share)
    return score
