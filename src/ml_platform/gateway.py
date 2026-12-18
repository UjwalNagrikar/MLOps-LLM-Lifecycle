"""OpenAI-compatible pass-through gateway with privacy-preserving telemetry."""

from __future__ import annotations

import json
import logging
import os
import secrets
import time
from collections import deque
from collections.abc import AsyncIterator

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from ml_platform.drift import population_stability_index
from ml_platform.quality import score_generation
from ml_platform.config import Settings

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(message)s")
LOGGER = logging.getLogger("ml_platform.gateway")
REQUESTS = Counter("ml_inference_requests_total", "Inference gateway requests", ["method", "status"])
LATENCY = Histogram("ml_inference_request_duration_seconds", "Inference request latency")
PROMPT_LENGTH = Histogram(
    "ml_inference_prompt_characters", "Approximate prompt size; text is not retained", buckets=(64, 128, 256, 512, 1024, 2048, 4096, float("inf"))
)
DRIFT_PSI = Gauge("ml_inference_prompt_size_psi", "PSI against configured training prompt-size baseline")
DRIFT_AVAILABLE = Gauge("ml_inference_drift_baseline_configured", "1 when a valid prompt-size baseline is configured")
QUALITY_SAMPLES = Counter("ml_quality_feedback_samples_total", "Observed labeled quality feedback samples")
QUALITY_EXACT_MATCH = Counter(
    "ml_quality_feedback_exact_match", "Sum of exact-match scores from observed feedback"
)
QUALITY_TOKEN_F1 = Counter(
    "ml_quality_feedback_token_f1", "Sum of token F1 scores from observed feedback"
)
_settings = Settings.from_env()
_reference_bins = list(_settings.drift_reference_bins)
_reference_counts = list(_settings.drift_reference_counts)
_observed: deque[int] = deque(maxlen=1000)
if not _reference_bins and not _reference_counts:
    DRIFT_AVAILABLE.set(0)
elif (
    _reference_bins
    and _reference_bins == sorted(set(_reference_bins))
    and all(value > 0 for value in _reference_bins)
    and len(_reference_counts) == len(_reference_bins) + 1
    and all(value >= 0 for value in _reference_counts)
    and sum(_reference_counts) > 0
):
    DRIFT_AVAILABLE.set(1)
else:
    raise ValueError("invalid drift baseline; provide ascending bins and one non-zero count per bin")

app = FastAPI(title="MLOps inference telemetry gateway", version="0.1.0")
_client = httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=10.0))
_provider = TracerProvider(resource=Resource.create({"service.name": "inference-telemetry-gateway"}))
if _settings.otel_exporter_otlp_endpoint:
    _provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
trace.set_tracer_provider(_provider)
_tracer = trace.get_tracer(__name__)


@app.middleware("http")
async def trace_request(request: Request, call_next):
    with _tracer.start_as_current_span("http.request") as span:
        span.set_attribute("http.request.method", request.method)
        route = request.scope.get("route")
        span.set_attribute(
            "http.route", getattr(route, "path", request.url.path)
        )
        try:
            response = await call_next(request)
            span.set_attribute("http.response.status_code", response.status_code)
            return response
        except Exception:
            span.set_status(trace.Status(trace.StatusCode.ERROR))
            raise


@app.middleware("http")
async def authenticate_inference(request: Request, call_next):
    protected = request.url.path.startswith("/v1/") or request.url.path == "/quality/feedback"
    expected_token = _settings.gateway_api_token
    if protected and expected_token:
        supplied = request.headers.get("authorization", "")
        expected = f"Bearer {expected_token}"
        if not secrets.compare_digest(supplied, expected):
            return Response(
                content='{"detail":"unauthorized"}',
                status_code=401,
                media_type="application/json",
                headers={"WWW-Authenticate": "Bearer"},
            )
    return await call_next(request)


def _count_bins(values: list[int], boundaries: list[int]) -> list[int]:
    counts = [0] * (len(boundaries) + 1)
    for value in values:
        index = next((i for i, boundary in enumerate(boundaries) if value <= boundary), len(boundaries))
        counts[index] += 1
    return counts


async def _read_limited_body(request: Request) -> bytes:
    limit = _settings.max_request_body_bytes
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            declared_size = int(content_length)
        except ValueError as error:
            raise HTTPException(status_code=400, detail="invalid Content-Length header") from error
        if declared_size > limit:
            raise HTTPException(status_code=413, detail="request body exceeds configured limit")
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > limit:
            raise HTTPException(status_code=413, detail="request body exceeds configured limit")
    return bytes(body)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/metrics")
async def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/quality/feedback")
async def quality_feedback(request: Request) -> dict[str, float]:
    try:
        payload = json.loads(await _read_limited_body(request))
    except (ValueError, UnicodeDecodeError) as error:
        raise HTTPException(status_code=400, detail="request body must be valid JSON") from error
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="request body must be a JSON object")
    prediction = payload.get("prediction")
    reference = payload.get("reference")
    if not isinstance(prediction, str) or not prediction.strip():
        raise HTTPException(status_code=422, detail="prediction must be a non-empty string")
    if not isinstance(reference, str) or not reference.strip():
        raise HTTPException(status_code=422, detail="reference must be a non-empty string")
    exact_match, token_f1 = score_generation(prediction, reference)
    QUALITY_SAMPLES.inc()
    QUALITY_EXACT_MATCH.inc(exact_match)
    QUALITY_TOKEN_F1.inc(token_f1)
    return {"exact_match": exact_match, "token_f1": token_f1}


@app.on_event("shutdown")
async def close_clients() -> None:
    await _client.aclose()
    _provider.shutdown()


@app.api_route("/v1/{path:path}", methods=["GET", "POST", "PUT", "DELETE"])
async def proxy(path: str, request: Request) -> Response:
    base_url = _settings.vllm_base_url
    if not base_url:
        raise HTTPException(status_code=503, detail="VLLM_BASE_URL is not configured")
    body = await _read_limited_body(request)
    prompt_size = 0
    if body:
        try:
            payload = json.loads(body)
            prompt_size = len(json.dumps(payload.get("messages", payload.get("prompt", ""))))
        except (json.JSONDecodeError, AttributeError, TypeError):
            prompt_size = len(body)

    headers = {
        key: value
        for key, value in request.headers.items()
        if key.lower() not in {"host", "content-length", "authorization"}
    }
    if _settings.vllm_api_token:
        headers["authorization"] = f"Bearer {_settings.vllm_api_token}"
    start = time.perf_counter()
    try:
        upstream_request = _client.build_request(
            request.method,
            f"{base_url.rstrip('/')}/v1/{path}",
            content=body,
            headers=headers,
            params=request.query_params,
        )
        upstream = await _client.send(upstream_request, stream=True)
    except httpx.HTTPError as error:
        LOGGER.exception("Inference upstream request failed")
        elapsed = time.perf_counter() - start
        REQUESTS.labels(request.method, "error").inc()
        LATENCY.observe(elapsed)
        PROMPT_LENGTH.observe(prompt_size)
        raise HTTPException(status_code=502, detail="Inference backend request failed") from error

    response_headers = {
        key: value
        for key, value in upstream.headers.items()
        if key.lower()
        not in {"content-length", "transfer-encoding", "connection", "content-encoding"}
    }

    async def relay() -> AsyncIterator[bytes]:
        status = "success" if upstream.is_success else "error"
        try:
            async for chunk in upstream.aiter_bytes():
                yield chunk
        except httpx.HTTPError:
            status = "error"
            LOGGER.exception("Inference response stream failed")
        finally:
            await upstream.aclose()
            REQUESTS.labels(request.method, status).inc()
            LATENCY.observe(time.perf_counter() - start)
            PROMPT_LENGTH.observe(prompt_size)
            _observed.append(prompt_size)
            if _reference_counts and len(_observed) >= min(100, _observed.maxlen or 100):
                observed_counts = _count_bins(list(_observed), _reference_bins)
                DRIFT_PSI.set(population_stability_index(_reference_counts, observed_counts))
            LOGGER.info(
                "inference_request method=%s status=%s prompt_characters=%d",
                request.method,
                status,
                prompt_size,
            )

    return StreamingResponse(
        relay(),
        status_code=upstream.status_code,
        headers=response_headers,
        media_type=None,
    )
