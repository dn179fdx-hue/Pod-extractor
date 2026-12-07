"""Phase 4 acceptance tests — Mode B AI flat design extraction.

All provider HTTP traffic is mocked with httpx.MockTransport — no real
API calls, no network access, and no real API keys (a fake value flows
through the code paths that must never log or persist it). The local
rembg step runs the real isnet-general-use engine like the Phase 2 suite.

Run: .venv\\Scripts\\python.exe -m pytest tests -q
"""
from __future__ import annotations

import base64
import io
import json
import logging

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.core.config import Settings
from backend.core.errors import AppError
from backend.main import create_app
from backend.services.ai_flat_extractor import (
    DEFAULT_MODELS,
    FLAT_DESIGN_PROMPT,
    PROVIDERS,
    AIFlatExtractor,
)
from tests.conftest import encode_png

FAKE_KEY = "sk-test-SECRET-KEY-XYZ-never-log-this"


# ----------------------------------------------------------------------
# Image helpers
# ----------------------------------------------------------------------
def make_mockup(size: int = 256) -> Image.Image:
    image = Image.new("RGB", (size, size), (238, 238, 238))
    draw = ImageDraw.Draw(image)
    # Rough t-shirt silhouette.
    draw.polygon(
        [
            (size * 0.35, size * 0.05), (size * 0.65, size * 0.05),
            (size * 0.90, size * 0.25), (size * 0.78, size * 0.40),
            (size * 0.70, size * 0.32), (size * 0.70, size * 0.95),
            (size * 0.30, size * 0.95), (size * 0.30, size * 0.32),
            (size * 0.22, size * 0.40), (size * 0.10, size * 0.25),
        ],
        fill=(70, 90, 140),
    )
    # Printed artwork area.
    draw.rectangle(
        [size * 0.40, size * 0.30, size * 0.60, size * 0.50],
        fill=(200, 40, 40),
    )
    return image


def make_flat_artwork(size: int = 256) -> Image.Image:
    """Stands in for the AI output: flat design on pure white."""
    image = Image.new("RGB", (size, size), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    draw.ellipse([size * 0.2, size * 0.2, size * 0.8, size * 0.8], fill=(20, 20, 20))
    return image


def b64_png(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def download_result(client: TestClient, url: str) -> Image.Image:
    response = client.get(url)
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "image/png"
    image = Image.open(io.BytesIO(response.content))
    image.load()
    return image


# ----------------------------------------------------------------------
# Mock transport plumbing (module-scoped client, per-test handler)
# ----------------------------------------------------------------------
AI_STATE: dict = {"handler": None}


def _router(request: httpx.Request) -> httpx.Response:
    handler = AI_STATE.get("handler")
    if handler is None:
        return httpx.Response(
            500, json={"error": {"message": "test handler not configured"}}
        )
    return handler(request)


@pytest.fixture(scope="module")
def mode_b_client(settings: Settings):
    app = create_app(settings)
    app.state.ai_extractor = AIFlatExtractor(
        settings, transport=httpx.MockTransport(_router)
    )
    with TestClient(app) as test_client:
        yield test_client


def openai_ok(flat: Image.Image):
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/images/edits")
        assert request.headers["Authorization"] == f"Bearer {FAKE_KEY}"
        return httpx.Response(
            200, json={"created": 1, "data": [{"b64_json": b64_png(flat)}]}
        )

    return handler


def gemini_ok(flat: Image.Image, model: str):
    def handler(request: httpx.Request) -> httpx.Response:
        assert f"/models/{model}:generateContent" in request.url.path
        assert request.headers["x-goog-api-key"] == FAKE_KEY
        body = json.loads(request.content)
        assert body["contents"][0]["parts"][0]["text"].startswith("Recreate")
        assert body["contents"][0]["parts"][1]["inlineData"]["data"]
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "inlineData": {
                                        "mimeType": "image/png",
                                        "data": b64_png(flat),
                                    }
                                }
                            ]
                        },
                        "finishReason": "STOP",
                    }
                ]
            },
        )

    return handler


def post_mode_b(client: TestClient, payload: bytes, name="mockup.png", mime="image/png", data=None):
    form = {"provider": "openai", "api_key": FAKE_KEY}
    if data:
        form.update(data)
    return client.post(
        "/api/extract/mode-b",
        files={"file": (name, io.BytesIO(payload), mime)},
        data=form,
    )


# ----------------------------------------------------------------------
# Full-chain endpoint tests (mocked AI + real isnet)
# ----------------------------------------------------------------------
def test_mode_b_openai_full_chain(mode_b_client):
    flat = make_flat_artwork()
    AI_STATE["handler"] = openai_ok(flat)

    response = post_mode_b(mode_b_client, encode_png(make_mockup()))
    assert response.status_code == 200, response.text
    body = response.json()

    assert body["mode"] == "mode_b"
    assert body["provider"] == "openai"
    assert body["ai_model"] == "gpt-image-1"
    assert body["model"] == "isnet-general-use"
    assert body["job_id"] != body["flat_job_id"]
    assert body["flat_width"] == flat.width
    assert body["flat_height"] == flat.height
    assert body["output_width"] == flat.width
    assert body["output_height"] == flat.height
    assert body["alpha_min"] < 100
    assert body["alpha_max"] >= 250
    assert body["transparent_ratio"] > 0.05
    assert body["total_time_ms"] >= body["ai_generation_ms"] >= 0
    assert body["flat_size_bytes"] > 0
    assert body["download_url"].endswith("/result")
    assert body["flat_download_url"].endswith("/result")

    cutout = download_result(mode_b_client, body["download_url"])
    assert cutout.format == "PNG"
    assert cutout.mode == "RGBA"
    assert cutout.size == flat.size
    center = cutout.getpixel((flat.width // 2, flat.height // 2))
    assert center[3] >= 250  # opaque artwork core survived
    assert center[0] < 80  # dark disc colours preserved

    flat_image = download_result(mode_b_client, body["flat_download_url"])
    assert flat_image.getpixel((0, 0))[:3] == (255, 255, 255)  # pure white corner


def test_mode_b_gemini_custom_model(mode_b_client):
    flat = make_flat_artwork()
    model = "gemini-my-custom-test"
    AI_STATE["handler"] = gemini_ok(flat, model)

    response = post_mode_b(
        mode_b_client,
        encode_png(make_mockup()),
        data={"provider": "gemini", "model": model},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["provider"] == "gemini"
    assert body["ai_model"] == model

    cutout = download_result(mode_b_client, body["download_url"])
    assert cutout.size == flat.size
    assert cutout.getchannel("A").getextrema()[0] < 100


def test_mode_b_prompt_hint_reaches_provider(mode_b_client):
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = request.content
        return httpx.Response(
            200, json={"data": [{"b64_json": b64_png(make_flat_artwork())}]}
        )

    AI_STATE["handler"] = handler
    response = post_mode_b(
        mode_b_client,
        encode_png(make_mockup()),
        data={"prompt_hint": "KEEP-THIS-HINT-SUMMER-2026"},
    )
    assert response.status_code == 200, response.text

    raw = captured["body"]
    assert FLAT_DESIGN_PROMPT.encode("utf-8") in raw
    assert b"KEEP-THIS-HINT-SUMMER-2026" in raw
    assert b'name="model"' in raw  # multipart carries the resolved model
    assert b"gpt-image-1" in raw


# ----------------------------------------------------------------------
# Request validation (never reaches the mock transport)
# ----------------------------------------------------------------------
def test_mode_b_requires_api_key(mode_b_client):
    AI_STATE["handler"] = None
    response = post_mode_b(mode_b_client, encode_png(make_mockup()), data={"api_key": ""})
    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == "missing_api_key"


def test_mode_b_rejects_unknown_provider(mode_b_client):
    AI_STATE["handler"] = None
    response = post_mode_b(mode_b_client, encode_png(make_mockup()), data={"provider": "stability"})
    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == "unsupported_ai_provider"


def test_mode_b_rejects_unknown_local_model(mode_b_client):
    AI_STATE["handler"] = None
    response = post_mode_b(mode_b_client, encode_png(make_mockup()), data={"local_model": "u2net"})
    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == "unsupported_model"


def test_mode_b_rejects_bmp(mode_b_client):
    AI_STATE["handler"] = None
    buffer = io.BytesIO()
    make_mockup().save(buffer, format="BMP")
    response = post_mode_b(mode_b_client, buffer.getvalue(), name="mockup.bmp", mime="image/bmp")
    assert response.status_code == 415, response.text
    assert response.json()["error"]["code"] == "unsupported_extension"


def test_mode_b_rejects_overlong_hint(mode_b_client):
    AI_STATE["handler"] = None
    response = post_mode_b(
        mode_b_client,
        encode_png(make_mockup()),
        data={"prompt_hint": "x" * 501},
    )
    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == "invalid_prompt_hint"


# ----------------------------------------------------------------------
# Cleanup + secret hygiene
# ----------------------------------------------------------------------
def test_mode_b_cleanup_when_removal_fails(mode_b_client, settings):
    # Valid PNG but below min_image_dimension → engine fails after the AI step.
    tiny = Image.new("RGB", (8, 8), (255, 255, 255))
    AI_STATE["handler"] = openai_ok(tiny)

    output_dir = settings.output_dir
    temp_dir = settings.temp_dir
    before = {p.name for p in output_dir.glob("*.png")}
    before_temp = {p.name for p in temp_dir.glob("*")}

    response = post_mode_b(mode_b_client, encode_png(make_mockup()))
    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == "image_too_small"

    assert {p.name for p in output_dir.glob("*.png")} == before
    assert {p.name for p in temp_dir.glob("*")} == before_temp


def test_api_key_never_logged_or_returned(mode_b_client, caplog):
    AI_STATE["handler"] = openai_ok(make_flat_artwork())
    with caplog.at_level(logging.DEBUG, logger="pod_extractor"):
        response = post_mode_b(mode_b_client, encode_png(make_mockup()))
    assert response.status_code == 200, response.text
    assert FAKE_KEY not in response.text
    assert FAKE_KEY not in caplog.text

    def broken(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": {"message": "backend exploded"}})

    AI_STATE["handler"] = broken
    with caplog.at_level(logging.DEBUG, logger="pod_extractor"):
        response = post_mode_b(mode_b_client, encode_png(make_mockup()))
    assert response.status_code == 502, response.text
    assert response.json()["error"]["code"] == "ai_provider_error"
    assert FAKE_KEY not in response.text
    assert FAKE_KEY not in caplog.text


# ----------------------------------------------------------------------
# Service-level provider error mapping (no endpoint, no rembg)
# ----------------------------------------------------------------------
def run_extract(
    settings: Settings,
    handler,
    mockup_file,
    tmp_path,
    provider="openai",
    api_key=FAKE_KEY,
    model=None,
    prompt_hint="",
):
    extractor = AIFlatExtractor(settings, transport=httpx.MockTransport(handler))
    return extractor.extract_flat(
        mockup_file,
        tmp_path / "flat.png",
        provider=provider,
        api_key=api_key,
        model=model,
        prompt_hint=prompt_hint,
    )


@pytest.fixture()
def mockup_file(tmp_path):
    path = tmp_path / "mockup.png"
    make_mockup(128).save(path, format="PNG")
    return path


def expect_app_error(handler, settings, mockup_file, tmp_path, code, status, provider="openai"):
    with pytest.raises(AppError) as excinfo:
        run_extract(settings, handler, mockup_file, tmp_path, provider=provider)
    assert excinfo.value.code == code
    assert excinfo.value.status_code == status
    assert FAKE_KEY not in str(excinfo.value.to_payload())
    return excinfo.value


def test_openai_401_maps_to_auth_failed(settings, mockup_file, tmp_path):
    def handler(request):
        return httpx.Response(
            401, json={"error": {"message": "Incorrect API key provided", "code": "invalid_api_key"}}
        )

    expect_app_error(handler, settings, mockup_file, tmp_path, "ai_auth_failed", 401)


def test_openai_429_maps_to_quota_exceeded(settings, mockup_file, tmp_path):
    def handler(request):
        return httpx.Response(429, json={"error": {"message": "Rate limit reached"}})

    expect_app_error(handler, settings, mockup_file, tmp_path, "ai_quota_exceeded", 429)


def test_openai_400_safety_maps_to_safety_blocked(settings, mockup_file, tmp_path):
    def handler(request):
        return httpx.Response(
            400,
            json={
                "error": {
                    "message": "Your request was rejected by our safety system.",
                    "code": "content_policy_violation",
                }
            },
        )

    expect_app_error(handler, settings, mockup_file, tmp_path, "ai_safety_blocked", 422)


def test_openai_500_maps_to_provider_error(settings, mockup_file, tmp_path):
    def handler(request):
        return httpx.Response(500, json={"error": {"message": "internal backend failure"}})

    expect_app_error(handler, settings, mockup_file, tmp_path, "ai_provider_error", 502)


def test_openai_404_maps_to_provider_error(settings, mockup_file, tmp_path):
    def handler(request):
        return httpx.Response(404, json={"error": {"message": "Unknown model name"}})

    error = expect_app_error(handler, settings, mockup_file, tmp_path, "ai_provider_error", 502)
    assert "404" in error.message


def test_openai_timeout_maps_to_ai_timeout(settings, mockup_file, tmp_path):
    def handler(request):
        raise httpx.ConnectTimeout("The read operation timed out", request=request)

    expect_app_error(handler, settings, mockup_file, tmp_path, "ai_timeout", 504)


def test_openai_network_error_maps_to_provider_error(settings, mockup_file, tmp_path):
    def handler(request):
        raise httpx.ConnectError("connection refused", request=request)

    expect_app_error(handler, settings, mockup_file, tmp_path, "ai_provider_error", 502)


def test_gemini_prompt_feedback_block_maps_to_safety(settings, mockup_file, tmp_path):
    def handler(request):
        return httpx.Response(
            200, json={"promptFeedback": {"blockReason": "SAFETY"}, "candidates": []}
        )

    expect_app_error(
        handler, settings, mockup_file, tmp_path, "ai_safety_blocked", 422, provider="gemini"
    )


def test_gemini_text_only_maps_to_invalid_response(settings, mockup_file, tmp_path):
    def handler(request):
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {"parts": [{"text": "I cannot draw that."}]},
                        "finishReason": "STOP",
                    }
                ]
            },
        )

    expect_app_error(
        handler, settings, mockup_file, tmp_path, "ai_invalid_response", 502, provider="gemini"
    )


def test_gemini_safety_finish_reason_maps_to_safety(settings, mockup_file, tmp_path):
    def handler(request):
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": "blocked"}]}, "finishReason": "PROHIBITED_CONTENT"}
                ]
            },
        )

    expect_app_error(
        handler, settings, mockup_file, tmp_path, "ai_safety_blocked", 422, provider="gemini"
    )


def test_openai_empty_data_maps_to_invalid_response(settings, mockup_file, tmp_path):
    def handler(request):
        return httpx.Response(200, json={"data": []})

    expect_app_error(handler, settings, mockup_file, tmp_path, "ai_invalid_response", 502)


def test_openai_url_only_maps_to_invalid_response(settings, mockup_file, tmp_path):
    def handler(request):
        return httpx.Response(200, json={"data": [{"url": "https://example.com/x.png"}]})

    expect_app_error(handler, settings, mockup_file, tmp_path, "ai_invalid_response", 502)


def test_openai_corrupt_image_maps_to_invalid_response(settings, mockup_file, tmp_path):
    def handler(request):
        return httpx.Response(
            200,
            json={"data": [{"b64_json": base64.b64encode(b"not-an-image-at-all").decode("ascii")}]},
        )

    expect_app_error(handler, settings, mockup_file, tmp_path, "ai_invalid_response", 502)


# ----------------------------------------------------------------------
# Unit-level checks
# ----------------------------------------------------------------------
def test_default_models_and_providers():
    assert DEFAULT_MODELS == {"openai": "gpt-image-1", "gemini": "gemini-2.5-flash-image"}
    assert PROVIDERS == ("openai", "gemini")


def test_resolve_model_defaults_and_custom(settings):
    extractor = AIFlatExtractor(settings)
    assert extractor.resolve_model("openai", None) == "gpt-image-1"
    assert extractor.resolve_model("gemini", None) == "gemini-2.5-flash-image"
    assert extractor.resolve_model("openai", " my-model ") == "my-model"
    with pytest.raises(AppError) as excinfo:
        extractor.resolve_model("stability", None)
    assert excinfo.value.code == "unsupported_ai_provider"


def test_extract_flat_requires_key(settings, mockup_file, tmp_path):
    extractor = AIFlatExtractor(settings)
    with pytest.raises(AppError) as excinfo:
        extractor.extract_flat(
            mockup_file, tmp_path / "flat.png", provider="openai", api_key="   "
        )
    assert excinfo.value.code == "missing_api_key"


# ----------------------------------------------------------------------
# Registry / health regression
# ----------------------------------------------------------------------
def test_registry_mode_b_available(client):
    modes = {m["id"]: m for m in client.get("/api/modes").json()["modes"]}
    assert modes["background"]["available"] is True
    assert modes["pattern"]["available"] is True


def test_health_reports_phase_4(client):
    body = client.get("/api/health").json()
    assert body["phase"] == 4
    assert body["status"] == "ok"
