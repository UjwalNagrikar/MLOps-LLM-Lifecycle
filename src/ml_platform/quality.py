"""Metric computation and fail-closed evaluation gates."""

from __future__ import annotations

import re
from collections import Counter
from math import isfinite
from typing import Any


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


def score_generation(prediction: str, reference: str) -> tuple[float, float]:
    """Return normalized exact match and multiset token F1 for one prediction."""
    exact_match = float(" ".join(_tokens(prediction)) == " ".join(_tokens(reference)))
    predicted, expected = Counter(_tokens(prediction)), Counter(_tokens(reference))
    overlap = sum((predicted & expected).values())
    if not predicted or not expected or overlap == 0:
        return exact_match, 0.0
    precision = overlap / sum(predicted.values())
    recall = overlap / sum(expected.values())
    return exact_match, 2 * precision * recall / (precision + recall)


def check_quality_gates(
    metrics: dict[str, Any], min_token_f1: float | None, min_exact_match: float | None = None
) -> None:
    """Raise when metrics are absent or any configured threshold is not satisfied."""
    sample_count = metrics.get("sample_count")
    if (
        isinstance(sample_count, bool)
        or not isinstance(sample_count, (int, float))
        or not isfinite(sample_count)
        or sample_count <= 0
        or not float(sample_count).is_integer()
    ):
        raise ValueError("evaluation sample_count must be a positive observed value")
    if min_token_f1 is None and min_exact_match is None:
        raise ValueError("at least one quality threshold must be configured")
    for metric, threshold in (("token_f1", min_token_f1), ("exact_match", min_exact_match)):
        if threshold is not None and (not isfinite(threshold) or not 0 <= threshold <= 1):
            raise ValueError(f"{metric} threshold must be between 0 and 1")
    required = {
        "token_f1": min_token_f1,
        "exact_match": min_exact_match,
    }
    for metric, threshold in required.items():
        if threshold is None:
            continue
        value = metrics.get(metric)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"required evaluation metric {metric!r} is missing")
        if not isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"evaluation metric {metric!r} must be between 0 and 1")
        passes = value >= threshold
        if not passes:
            raise ValueError(f"quality gate failed: {metric}={value:.6f}, threshold={threshold}")
