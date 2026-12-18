from dataclasses import replace
import logging

import httpx
from fastapi.testclient import TestClient

import ml_platform.gateway as gateway


def test_gateway_health_and_metrics_proxy_without_logging_content(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    outgoing_headers = {}

    async def upstream(request, stream=False):
        outgoing_headers.update(request.headers)
        return httpx.Response(200, json={"ok": True}, request=request)

    monkeypatch.setattr(gateway._client, "send", upstream)
    with TestClient(gateway.app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        response = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "private prompt content"}]},
        )
        feedback = client.post(
            "/quality/feedback",
            json={"prediction": "measured answer", "reference": "measured answer"},
        )
        metrics = client.get("/metrics")

    assert response.status_code == 200
    assert response.json() == {"ok": True}
    assert feedback.json() == {"exact_match": 1.0, "token_f1": 1.0}
    assert "ml_inference_requests_total" in metrics.text
    assert "ml_quality_feedback_token_f1_total" in metrics.text
    assert "private prompt content" not in caplog.text
    assert "authorization" not in outgoing_headers


def test_gateway_authenticates_protected_routes(monkeypatch):
    monkeypatch.setattr(
        gateway, "_settings", replace(gateway._settings, gateway_api_token="gateway-secret")
    )
    with TestClient(gateway.app) as client:
        unauthorized = client.post("/quality/feedback", json={"prediction": "x", "reference": "x"})
        authorized = client.post(
            "/quality/feedback",
            json={"prediction": "x", "reference": "x"},
            headers={"Authorization": "Bearer gateway-secret"},
        )

    assert unauthorized.status_code == 401
    assert authorized.status_code == 200


def test_gateway_rejects_oversized_body(monkeypatch):
    monkeypatch.setattr(
        gateway, "_settings", replace(gateway._settings, max_request_body_bytes=16)
    )
    with TestClient(gateway.app) as client:
        response = client.post(
            "/quality/feedback",
            content=b'{"prediction":"this payload is too large"}',
            headers={"content-type": "application/json"},
        )

    assert response.status_code == 413


def test_gateway_streams_server_sent_events(monkeypatch):
    async def upstream(request, stream=False):
        assert stream is True
        return httpx.Response(
            200,
            content=b"data: {\"choices\": []}\n\n",
            headers={"content-type": "text/event-stream"},
            request=request,
        )

    monkeypatch.setattr(gateway._client, "send", upstream)
    with TestClient(gateway.app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"stream": True, "messages": [{"role": "user", "content": "hello"}]},
        )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.text.startswith("data:")
