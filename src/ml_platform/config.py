"""Typed environment-backed application settings."""

from __future__ import annotations

import os
from dataclasses import dataclass
from math import isfinite


def _optional_float(name: str) -> float | None:
    value = os.getenv(name)
    if not value:
        return None
    try:
        parsed = float(value)
    except ValueError as error:
        raise ValueError(f"{name} must be a number") from error
    if not isfinite(parsed) or not 0 <= parsed <= 1:
        raise ValueError(f"{name} must be between 0 and 1")
    return parsed


def _int_tuple(name: str) -> tuple[int, ...]:
    value = os.getenv(name, "")
    if not value.strip():
        return ()
    try:
        return tuple(int(item.strip()) for item in value.split(","))
    except ValueError as error:
        raise ValueError(f"{name} must be a comma-separated list of integers") from error


def _positive_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if not value:
        return default
    try:
        parsed = int(value)
    except ValueError as error:
        raise ValueError(f"{name} must be a positive integer") from error
    if parsed <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return parsed


@dataclass(frozen=True)
class Settings:
    mlflow_tracking_uri: str | None
    vllm_base_url: str | None
    gateway_api_token: str | None
    vllm_api_token: str | None
    max_request_body_bytes: int
    otel_exporter_otlp_endpoint: str | None
    eval_min_token_f1: float | None
    eval_min_exact_match: float | None
    drift_reference_bins: tuple[int, ...]
    drift_reference_counts: tuple[int, ...]

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            mlflow_tracking_uri=os.getenv("MLFLOW_TRACKING_URI") or None,
            vllm_base_url=os.getenv("VLLM_BASE_URL") or None,
            gateway_api_token=os.getenv("GATEWAY_API_TOKEN") or None,
            vllm_api_token=os.getenv("VLLM_API_TOKEN") or None,
            max_request_body_bytes=_positive_int("MAX_REQUEST_BODY_BYTES", 1_048_576),
            otel_exporter_otlp_endpoint=os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT") or None,
            eval_min_token_f1=_optional_float("EVAL_MIN_TOKEN_F1"),
            eval_min_exact_match=_optional_float("EVAL_MIN_EXACT_MATCH"),
            drift_reference_bins=_int_tuple("DRIFT_REFERENCE_BINS"),
            drift_reference_counts=_int_tuple("DRIFT_REFERENCE_COUNTS"),
        )
