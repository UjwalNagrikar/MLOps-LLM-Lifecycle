"""Rollback the KServe canary to stable traffic when Prometheus thresholds breach."""

from __future__ import annotations

import logging
import os

import httpx
from kubernetes import client, config

LOGGER = logging.getLogger(__name__)


def query_value(prometheus_url: str, query: str) -> float:
    response = httpx.get(
        f"{prometheus_url.rstrip('/')}/api/v1/query", params={"query": query}, timeout=10.0
    )
    response.raise_for_status()
    payload = response.json()
    if payload.get("status") != "success" or not payload["data"]["result"]:
        raise RuntimeError(f"Prometheus returned no usable result for query: {query}")
    return float(payload["data"]["result"][0]["value"][1])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    prometheus_url = os.environ["PROMETHEUS_URL"]
    namespace = os.getenv("K8S_NAMESPACE", "ml-serving")
    service_name = os.getenv("INFERENCE_SERVICE_NAME", "qwen-instruct")
    error_limit = float(os.getenv("ROLLBACK_ERROR_RATIO", "0.05"))
    latency_limit = float(os.getenv("ROLLBACK_P95_SECONDS", "2.0"))
    error_ratio = query_value(
        prometheus_url,
        'sum(rate(ml_inference_requests_total{status="error"}[5m])) '
        "/ clamp_min(sum(rate(ml_inference_requests_total[5m])), 0.001)",
    )
    p95_latency = query_value(
        prometheus_url,
        "histogram_quantile(0.95, "
        "sum(rate(ml_inference_request_duration_seconds_bucket[5m])) by (le))",
    )
    LOGGER.info(
        "Canary safety check error_ratio=%.6f p95_latency_seconds=%.6f",
        error_ratio,
        p95_latency,
    )
    if error_ratio <= error_limit and p95_latency <= latency_limit:
        return

    config.load_incluster_config()
    api = client.CustomObjectsApi()
    api.patch_namespaced_custom_object(
        group="serving.kserve.io",
        version="v1beta1",
        namespace=namespace,
        plural="inferenceservices",
        name=service_name,
        body={"spec": {"predictor": {"canaryTrafficPercent": 0}}},
    )
    LOGGER.error(
        "Canary traffic set to zero after safety threshold breach: error_ratio=%.6f p95=%.6f",
        error_ratio,
        p95_latency,
    )


if __name__ == "__main__":
    main()
