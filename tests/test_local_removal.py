"""Phase 2 acceptance tests — local background removal.

Run: .venv\\Scripts\\python.exe -m pytest tests -q
The first run downloads the isnet-general-use ONNX model (~170 MB) into
storage/models. Set POD_TEST_BIREFNET=1 to also exercise birefnet-general,
or POD_TEST_BIREFNET_LITE=1 for birefnet-general-lite (~215 MB download).
Decontaminate-gate, fallback and LRU-eviction tests run the engine directly
with rembg's remove()/new_session() monkeypatched, so they never download
or run a model.
"""
from __future__ import annotations

import io
import os
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw
from pydantic import ValidationError

from backend.core.config import Settings
from backend.services.local_remover import MAX_CACHED_SESSIONS, LocalRemovalEngine
from tests.conftest import (
    encode,
    encode_png,
    make_complex_background,
    make_detailed_artwork,
    make_plain_background,
)


def post_image(client, payload: bytes, name="test.png", mime="image/png", model=None):
    data = {"model": model} if model is not None else {}
    return client.post(
        "/api/extract/local",
        files={"file": (name, io.BytesIO(payload), mime)},
        data=data,
    )


def download_result(client, url: str) -> Image.Image:
    response = client.get(url)
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "image/png"
    image = Image.open(io.BytesIO(response.content))
    image.load()
    return image


def assert_valid_cutout(response, source: Image.Image):
    assert response.status_code == 200, response.text
    body = response.json()

    assert body["output_width"] == source.width
    assert body["output_height"] == source.height
    assert body["input_width"] == source.width
    assert body["input_height"] == source.height
    assert body["processing_time_ms"] >= 0
    assert body["device"] in {"cpu", "cuda"}
    assert body["model"] in {
        "isnet-general-use",
        "birefnet-general-lite",
        "birefnet-general",
    }
    assert 0 <= body["alpha_min"] < 255
    assert body["alpha_max"] <= 255
    assert 0.0 < body["transparent_ratio"] <= 1.0
    assert body["output_size_bytes"] > 0
    assert body["download_url"].endswith("/result")
    return body


def test_health_still_ok(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["storage"]["model_cache_dir"] is True


def test_registry_supports_requested_models(client):
    body = client.get("/api/models/local").json()
    models = {item["id"]: item for item in body["models"]}
    assert set(models) == {
        "isnet-general-use",
        "birefnet-general-lite",
        "birefnet-general",
    }
    assert all(item["available"] for item in models.values())
    assert body["default"] == "isnet-general-use"
    assert "CPUExecutionProvider" in body["runtime"]["available"]


def test_plain_background(client):
    source = make_plain_background()
    response = post_image(client, encode_png(source))
    body = assert_valid_cutout(response, source)
    assert body["alpha_min"] < 50
    assert body["transparent_ratio"] > 0.2

    cutout = download_result(client, body["download_url"])
    assert cutout.format == "PNG"
    assert cutout.mode == "RGBA"
    assert cutout.size == source.size

    alpha = cutout.getchannel("A")
    assert alpha.getextrema()[0] < 50
    assert alpha.getextrema()[1] == 255

    center = (source.width // 2, source.height // 2)
    original = source.convert("RGB").getpixel(center)
    extracted = cutout.getpixel(center)
    # The model interpolates the mask, so interior colors may shift slightly.
    assert all(abs(e - o) <= 5 for e, o in zip(extracted[:3], original))
    assert extracted[3] >= 250


def test_complex_background(client):
    source = make_complex_background()
    response = post_image(client, encode_png(source))
    body = assert_valid_cutout(response, source)

    cutout = download_result(client, body["download_url"])
    assert cutout.size == source.size
    assert cutout.getchannel("A").getextrema()[0] < 250


def test_detailed_artwork(client):
    source = make_detailed_artwork()
    response = post_image(client, encode_png(source))
    body = assert_valid_cutout(response, source)

    cutout = download_result(client, body["download_url"])
    assert cutout.size == source.size
    assert cutout.getchannel("A").getextrema()[0] < 250


@pytest.mark.parametrize(
    "fmt,mime,name",
    [("JPEG", "image/jpeg", "test.jpg"), ("WEBP", "image/webp", "test.webp")],
)
def test_supported_formats(client, fmt, mime, name):
    source = make_plain_background(256)
    response = post_image(client, encode(source, fmt), name=name, mime=mime)
    body = assert_valid_cutout(response, source)
    assert body["input_format"] == fmt
    cutout = download_result(client, body["download_url"])
    assert cutout.format == "PNG"
    assert cutout.mode == "RGBA"


def test_invalid_corrupt_image(client):
    response = post_image(client, b"\x89PNG\r\n\x1a\nthis-is-not-a-png")
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_image"


def test_invalid_extension(client):
    response = post_image(client, b"whatever", name="note.gif", mime="image/gif")
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "unsupported_extension"


def test_image_dimensions_exceeded(client):
    source = Image.new("RGB", (2200, 120), (255, 255, 255))
    response = post_image(client, encode_png(source), name="wide.png")
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "image_dimensions_exceeded"


def test_image_too_small(client):
    source = Image.new("RGB", (8, 8), (255, 255, 255))
    response = post_image(client, encode_png(source), name="tiny.png")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "image_too_small"


def test_unsupported_model(client):
    response = post_image(client, encode_png(make_plain_background(64)), model="u2net")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "unsupported_model"


def test_birefnet_lite_model_accepted(client):
    """birefnet-general-lite must pass validation without any download."""
    engine: LocalRemovalEngine = client.app.state.local_engine
    engine.validate_model("birefnet-general-lite")  # must not raise
    assert "birefnet-general-lite" in engine.supported_models()


def test_output_endpoint_rejects_bad_ids(client):
    assert client.get("/api/extract/local/not-a-job/result").status_code == 400
    assert client.get(f"/api/extract/local/{'0' * 32}/result").status_code == 404


def test_session_reused_and_temp_cleaned(client, settings):
    before = set(settings.temp_dir.iterdir())
    engine = client.app.state.local_engine
    count_before = engine.session_count()

    for _ in range(2):
        response = post_image(client, encode_png(make_plain_background(128)))
        assert response.status_code == 200, response.text

    assert engine.session_count() == count_before
    assert engine.session_count() == 1
    assert set(settings.temp_dir.iterdir()) == before


def test_phase1_endpoint_unchanged(client):
    response = client.post(
        "/api/extract",
        files={"file": ("x.png", io.BytesIO(encode_png(make_plain_background(64))), "image/png")},
        data={"mode": "background"},
    )
    assert response.status_code == 501
    assert response.json()["error"]["code"] == "phase_not_implemented"


@pytest.mark.slow
@pytest.mark.skipif(
    os.getenv("POD_TEST_BIREFNET") != "1",
    reason="birefnet-general is a large download; set POD_TEST_BIREFNET=1 to run",
)
def test_birefnet_general_model(client):
    source = make_plain_background(256)
    response = post_image(client, encode_png(source), model="birefnet-general")

    # On machines with < 4 GB free RAM the ONNX Runtime fails to allocate;
    # the API must surface that as a clear error instead of crashing.
    body = response.json()
    if response.status_code == 507:
        assert body["error"]["code"] == "insufficient_memory"
        pytest.skip(f"Machine lacks RAM for birefnet-general: {body['error']['message']}")
    assert response.status_code == 200, response.text
    body = assert_valid_cutout(response, source)
    assert body["model"] == "birefnet-general"
    cutout = download_result(client, body["download_url"])
    assert cutout.size == source.size


@pytest.mark.slow
@pytest.mark.skipif(
    os.getenv("POD_TEST_BIREFNET_LITE") != "1",
    reason="birefnet-general-lite is a ~215 MB download; set POD_TEST_BIREFNET_LITE=1 to run",
)
def test_birefnet_lite_general_model(client):
    source = make_plain_background(256)
    response = post_image(client, encode_png(source), model="birefnet-general-lite")
    assert response.status_code == 200, response.text
    body = assert_valid_cutout(response, source)
    assert body["model"] == "birefnet-general-lite"
    cutout = download_result(client, body["download_url"])
    assert cutout.size == source.size


# ---------------------------------------------------------------------------
# Engine — decontaminate pixel-budget gate (rembg.remove monkeypatched)
# ---------------------------------------------------------------------------
def _fake_session() -> SimpleNamespace:
    """Session stand-in good enough for the engine's non-inference paths."""
    return SimpleNamespace(
        inner_session=SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])
    )


def _fake_cutout(size: int = 512) -> Image.Image:
    """RGBA cutout with a transparent margin, as rembg.remove would return."""
    img = Image.new("RGBA", (size, size), (12, 34, 56, 0))
    ImageDraw.Draw(img).ellipse(
        [size // 4, size // 4, size - size // 4, size - size // 4],
        fill=(12, 34, 56, 255),
    )
    return img


def _engine_with_fake_session(settings: Settings) -> LocalRemovalEngine:
    engine = LocalRemovalEngine(settings)
    engine._sessions["isnet-general-use"] = _fake_session()
    engine._session_devices["isnet-general-use"] = "cpu"
    return engine


def _write_source(tmp_path, size: int = 512) -> tuple:
    source = make_plain_background(size)
    src = tmp_path / "src.png"
    source.save(src)
    return src, tmp_path / "out.png"


def test_decontaminate_enabled_within_budget(tmp_path, monkeypatch):
    settings = Settings(decontaminate_max_pixels=1_000_000)
    engine = _engine_with_fake_session(settings)
    src, dst = _write_source(tmp_path, 512)  # 512*512 = 262,144 px ≤ 1 MP

    captured = []

    def fake_remove(image, session=None, **kwargs):
        captured.append(kwargs.get("decontaminate"))
        return _fake_cutout(512)

    monkeypatch.setattr("rembg.remove", fake_remove)
    result = engine.remove(src, dst, "isnet-general-use")

    assert captured == [True]
    assert dst.is_file()
    assert result.output_width == 512 and result.output_height == 512
    assert result.output_path == dst


def test_decontaminate_disabled_over_budget(tmp_path, monkeypatch):
    settings = Settings(decontaminate_max_pixels=100_000)
    engine = _engine_with_fake_session(settings)
    src, dst = _write_source(tmp_path, 512)  # 262,144 px > 100k

    captured = []

    def fake_remove(image, session=None, **kwargs):
        captured.append(kwargs.get("decontaminate"))
        return _fake_cutout(512)

    monkeypatch.setattr("rembg.remove", fake_remove)
    engine.remove(src, dst, "isnet-general-use")

    assert captured == [False]
    assert dst.is_file()


def test_decontaminate_disabled_by_zero_budget(tmp_path, monkeypatch):
    settings = Settings(decontaminate_max_pixels=0)
    engine = _engine_with_fake_session(settings)
    src, dst = _write_source(tmp_path, 64)

    captured = []

    def fake_remove(image, session=None, **kwargs):
        captured.append(kwargs.get("decontaminate"))
        return _fake_cutout(64)

    monkeypatch.setattr("rembg.remove", fake_remove)
    engine.remove(src, dst, "isnet-general-use")

    assert captured == [False]


def test_decontaminate_failure_falls_back_to_plain_cutout(tmp_path, monkeypatch):
    """A pymatting failure must degrade to the plain cutout, not a 500."""
    settings = Settings()  # default budget; 512x512 comfortably within
    engine = _engine_with_fake_session(settings)
    src, dst = _write_source(tmp_path, 512)

    calls = []

    def flaky_remove(image, session=None, **kwargs):
        calls.append(kwargs.get("decontaminate"))
        if kwargs.get("decontaminate"):
            raise RuntimeError("pymatting exploded")
        return _fake_cutout(512)

    monkeypatch.setattr("rembg.remove", flaky_remove)
    result = engine.remove(src, dst, "isnet-general-use")

    assert calls == [True, False]
    assert dst.is_file()
    assert result.output_path == dst


def test_plain_removal_failure_maps_to_processing_error(tmp_path, monkeypatch):
    settings = Settings(decontaminate_max_pixels=0)
    engine = _engine_with_fake_session(settings)
    src, dst = _write_source(tmp_path, 64)

    def broken_remove(image, session=None, **kwargs):
        raise RuntimeError("inference boom")

    monkeypatch.setattr("rembg.remove", broken_remove)
    from backend.core.errors import AppError

    with pytest.raises(AppError) as excinfo:
        engine.remove(src, dst, "isnet-general-use")
    assert excinfo.value.code == "processing_failed"


# ---------------------------------------------------------------------------
# Engine — LRU session eviction (rembg.new_session monkeypatched)
# ---------------------------------------------------------------------------
def _patch_new_session(monkeypatch, created: list):
    def fake_new_session(model_name, *args, **kwargs):
        created.append(model_name)
        return _fake_session()

    monkeypatch.setattr("rembg.new_session", fake_new_session)


def test_lru_eviction_caps_resident_sessions(monkeypatch):
    created: list = []
    _patch_new_session(monkeypatch, created)
    engine = LocalRemovalEngine(Settings())

    for model in ("isnet-general-use", "birefnet-general-lite", "birefnet-general"):
        engine._ensure_session(model)

    assert engine.session_count() == MAX_CACHED_SESSIONS == 2
    assert created == ["isnet-general-use", "birefnet-general-lite", "birefnet-general"]

    # The least recently used (isnet) was evicted; requesting it reloads.
    engine._ensure_session("isnet-general-use")
    assert created.count("isnet-general-use") == 2
    assert engine.session_count() == 2


def test_lru_cache_hit_touches_recency(monkeypatch):
    created: list = []
    _patch_new_session(monkeypatch, created)
    engine = LocalRemovalEngine(Settings())

    engine._ensure_session("isnet-general-use")  # A
    engine._ensure_session("birefnet-general")  # B
    engine._ensure_session("isnet-general-use")  # touch A → A becomes MRU
    engine._ensure_session("birefnet-general-lite")  # C → evicts B, not A

    assert created.count("birefnet-general") == 1  # B was loaded only once
    # B was the evicted session: requesting it again must load it anew.
    engine._ensure_session("birefnet-general")
    assert created.count("birefnet-general") == 2
    assert engine.session_count() == 2


def test_settings_reject_invalid_quality_knobs():
    with pytest.raises(ValidationError):
        Settings(alpha_visibility_floor=300)
    with pytest.raises(ValidationError):
        Settings(alpha_visibility_floor=-1)
    with pytest.raises(ValidationError):
        Settings(decontaminate_max_pixels=-1)
    assert Settings(alpha_visibility_floor=0).alpha_visibility_floor == 0
    assert Settings(decontaminate_max_pixels=0).decontaminate_max_pixels == 0
