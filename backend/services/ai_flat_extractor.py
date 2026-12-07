"""Mode B — AI flat design extraction (Phase 4).

Calls a cloud image model to redraw the printed artwork of a garment
mockup as a clean, flat 2D design on a pure white background. The white
flat image then feeds the existing local rembg engine and PostProcessor,
which turn it into the print-ready transparent cutout.

Providers
- openai  ``POST {openai_base_url}/images/edits``   (multipart, gpt-image-1)
- gemini  ``POST {gemini_base_url}/models/{model}:generateContent`` (JSON)

API keys live for the duration of a single request only: they are never
written to disk, never logged, and never included in error details or
responses. The HTTP transport is httpx (already used by the test stack);
no PyTorch and no new heavy dependency is introduced.

RAM hygiene: the provider response is decoded once into bytes, handed to
Pillow, saved straight to disk and released; the base64 strings and byte
buffers are ``del``-eted as soon as the next step consumes them. Nothing
larger than one source image and one generated image is held at a time.
"""
from __future__ import annotations

import base64
import binascii
import io
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from PIL import Image, UnidentifiedImageError

from backend.core.config import Settings
from backend.core.errors import AppError

if TYPE_CHECKING:  # httpx is imported lazily at runtime
    import httpx

logger = logging.getLogger("pod_extractor.ai_flat_extractor")

__all__ = [
    "PROVIDERS",
    "DEFAULT_MODELS",
    "FLAT_DESIGN_PROMPT",
    "AIFlatExtractor",
    "AIFlatResult",
]

#: Supported AI providers (validated before any HTTP call).
PROVIDERS = ("openai", "gemini")

#: Default generation model per provider when the client sends none.
DEFAULT_MODELS = {
    "openai": "gpt-image-1",
    "gemini": "gemini-2.5-flash-image",
}

#: Fixed system prompt: redraw the garment print as flat 2D art on white,
#: preserving text, colours and details bit-faithfully.
FLAT_DESIGN_PROMPT = (
    "Recreate the printed graphic/design on the garment in this product "
    "mockup photo as a standalone flat 2D artwork. Output ONLY the artwork "
    "itself, centered on a pure solid white background (#FFFFFF). No "
    "garment, no fabric texture, no model, no shadows, no mockup elements, "
    "no frame, no watermark, no extra text outside the design. Preserve the "
    "original design exactly: keep every letter, word, spelling, font style, "
    "color, layout, proportion and fine detail unchanged. Do not add, remove "
    "or reinterpret any element. Sharp clean edges, flat colors, uniform "
    "white background."
)

#: Substrings that mark a provider refusal as a content-policy block.
_SAFETY_MARKERS = (
    "content_policy",
    "content policy",
    "safety system",
    "safety",
    "blocked",
    "prohibited",
    "flagged",
    "policy violation",
)

#: Gemini finishReason values that mean the content was filtered.
_GEMINI_SAFETY_FINISH_REASONS = {
    "SAFETY",
    "IMAGE_SAFETY",
    "PROHIBITED_CONTENT",
    "BLOCKLIST",
    "SPII",
    "RECITATION",
}

_MIME_BY_SUFFIX = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}

_ERROR_SNIPPET_MAX = 300


def _snippet(text: Any, limit: int = _ERROR_SNIPPET_MAX) -> str:
    """Collapse whitespace and truncate — provider bodies are log-unfriendly."""
    cleaned = " ".join(str(text).split()) if text is not None else ""
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 3] + "..."


@dataclass
class AIFlatResult:
    """Outcome of one AI flattening call."""

    output_path: Path
    provider: str
    model: str
    generation_ms: int
    image_width: int
    image_height: int
    image_format: str
    output_size_bytes: int

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["output_path"] = str(self.output_path)
        return data


class AIFlatExtractor:
    """Turns a garment mockup into a flat white-background design via AI."""

    def __init__(
        self,
        settings: Settings,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._settings = settings
        # Injectable httpx transport (tests use httpx.MockTransport; the app
        # passes None so httpx builds its default network transport).
        self._transport = transport

    # ------------------------------------------------------------------
    # Validation helpers
    # ------------------------------------------------------------------
    def validate_provider(self, provider: str) -> None:
        if provider not in PROVIDERS:
            raise AppError(
                "unsupported_ai_provider",
                f"Provider AI '{provider}' không được hỗ trợ.",
                422,
                detail={"allowed": list(PROVIDERS)},
            )

    def resolve_model(self, provider: str, model: str | None) -> str:
        """Return the requested model, or the provider default when empty."""
        self.validate_provider(provider)
        chosen = (model or "").strip()
        if not chosen:
            if provider == "openai":
                chosen = self._settings.ai_default_openai_model
            else:
                chosen = self._settings.ai_default_gemini_model
        return chosen

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def extract_flat(
        self,
        source: Path,
        destination: Path,
        *,
        provider: str,
        api_key: str,
        model: str | None = None,
        prompt_hint: str = "",
    ) -> AIFlatResult:
        """Generate the flat artwork for ``source`` and save it as PNG."""
        import httpx

        self.validate_provider(provider)
        if not api_key or not api_key.strip():
            raise AppError(
                "missing_api_key",
                "Thiếu API key của provider AI.",
                422,
            )
        key = api_key.strip()
        model_name = self.resolve_model(provider, model)

        hint = " ".join(prompt_hint.split())
        if len(hint) > self._settings.max_prompt_hint_chars:
            raise AppError(
                "invalid_prompt_hint",
                f"Gợi ý prompt vượt quá {self._settings.max_prompt_hint_chars} ký tự.",
                422,
                detail={"max_chars": self._settings.max_prompt_hint_chars},
            )
        prompt = FLAT_DESIGN_PROMPT
        if hint:
            prompt += (
                "\n\nAdditional user instruction (apply only if it does not "
                f"conflict with the rules above): {hint}"
            )

        if not source.is_file():
            raise AppError(
                "invalid_image",
                "File ảnh mockup không tồn tại.",
                400,
                detail={"file": source.name},
            )
        image_bytes = source.read_bytes()

        started = time.perf_counter()
        timeout = httpx.Timeout(float(self._settings.ai_timeout_seconds))
        try:
            with httpx.Client(timeout=timeout, transport=self._transport) as client:
                if provider == "openai":
                    encoded = self._call_openai(
                        client, image_bytes, source, prompt, key, model_name
                    )
                else:
                    encoded = self._call_gemini(
                        client, image_bytes, source, prompt, key, model_name
                    )
        finally:
            del image_bytes  # release the uploaded mockup buffer right away
        generation_ms = int((time.perf_counter() - started) * 1000)

        return self._decode_and_save(
            encoded, destination, provider, model_name, generation_ms
        )

    # ------------------------------------------------------------------
    # Provider calls
    # ------------------------------------------------------------------
    def _call_openai(
        self,
        client: httpx.Client,
        image_bytes: bytes,
        source: Path,
        prompt: str,
        api_key: str,
        model: str,
    ) -> str:
        url = f"{self._settings.openai_base_url.rstrip('/')}/images/edits"
        data: dict[str, str] = {"prompt": prompt, "model": model}
        if model.startswith("gpt-image"):
            # Keep text/colors of the input design faithful (gpt-image-1 only).
            data["input_fidelity"] = "high"
        files = {"image": (source.name, image_bytes, _MIME_BY_SUFFIX.get(source.suffix.lower(), "image/png"))}
        headers = {"Authorization": f"Bearer {api_key}"}

        response = self._send(
            lambda: client.post(url, headers=headers, data=data, files=files)
        )
        if response.status_code != 200:
            self._raise_provider_error("openai", response)

        try:
            payload = response.json()
        except ValueError as exc:
            raise AppError(
                "ai_invalid_response",
                "Provider OpenAI trả về nội dung không phải JSON.",
                502,
            ) from exc
        items = payload.get("data") if isinstance(payload, dict) else None
        first = items[0] if isinstance(items, list) and items else None
        if not isinstance(first, dict):
            raise AppError(
                "ai_invalid_response",
                "Provider OpenAI không trả về ảnh nào trong phản hồi.",
                502,
            )
        encoded = first.get("b64_json")
        if not encoded:
            if first.get("url"):
                raise AppError(
                    "ai_invalid_response",
                    f"Model '{model}' trả về URL thay vì ảnh base64; "
                    "hãy dùng model gpt-image-1.",
                    502,
                )
            raise AppError(
                "ai_invalid_response",
                "Provider OpenAI không trả về dữ liệu ảnh (b64_json).",
                502,
            )
        return str(encoded)

    def _call_gemini(
        self,
        client: httpx.Client,
        image_bytes: bytes,
        source: Path,
        prompt: str,
        api_key: str,
        model: str,
    ) -> str:
        encoded_input = base64.b64encode(image_bytes).decode("ascii")
        url = f"{self._settings.gemini_base_url.rstrip('/')}/models/{model}:generateContent"
        headers = {"x-goog-api-key": api_key}
        body = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {
                            "inlineData": {
                                "mimeType": _MIME_BY_SUFFIX.get(
                                    source.suffix.lower(), "image/png"
                                ),
                                "data": encoded_input,
                            }
                        },
                    ]
                }
            ]
        }

        response = self._send(lambda: client.post(url, headers=headers, json=body))
        if response.status_code != 200:
            self._raise_provider_error("gemini", response)

        try:
            payload = response.json()
        except ValueError as exc:
            raise AppError(
                "ai_invalid_response",
                "Provider Gemini trả về nội dung không phải JSON.",
                502,
            ) from exc
        return self._gemini_image_b64(payload, model)

    @staticmethod
    def _gemini_image_b64(payload: dict, model: str) -> str:
        """Extract the generated image from a Gemini generateContent body."""
        feedback = payload.get("promptFeedback")
        block = feedback.get("blockReason") if isinstance(feedback, dict) else None
        if block:
            raise AppError(
                "ai_safety_blocked",
                f"Provider Gemini chặn nội dung ({block}).",
                422,
                detail={"provider": "gemini", "block_reason": str(block)},
            )

        candidates = payload.get("candidates") or []
        candidate = candidates[0] if candidates else None
        if not isinstance(candidate, dict):
            raise AppError(
                "ai_invalid_response",
                "Provider Gemini không trả về kết quả tạo ảnh.",
                502,
            )

        finish = str(candidate.get("finishReason") or "").upper()
        if finish in _GEMINI_SAFETY_FINISH_REASONS:
            raise AppError(
                "ai_safety_blocked",
                f"Provider Gemini chặn nội dung ({finish}).",
                422,
                detail={"provider": "gemini", "finish_reason": finish},
            )

        content = candidate.get("content")
        parts = content.get("parts") if isinstance(content, dict) else None
        for part in parts or []:
            if not isinstance(part, dict):
                continue
            inline = part.get("inlineData") or part.get("inline_data")
            if isinstance(inline, dict) and inline.get("data"):
                return str(inline["data"])

        if finish and finish not in {"STOP", ""}:
            raise AppError(
                "ai_invalid_response",
                f"Provider Gemini kết thúc bất thường ({finish}) và không có ảnh.",
                502,
            )
        raise AppError(
            "ai_invalid_response",
            f"Model '{model}' không trả về ảnh (chỉ có văn bản hoặc phản hồi rỗng).",
            502,
        )

    # ------------------------------------------------------------------
    # Transport + error mapping
    # ------------------------------------------------------------------
    def _send(self, send: Callable[[], httpx.Response]) -> httpx.Response:
        import httpx

        try:
            return send()
        except httpx.TimeoutException as exc:
            raise AppError(
                "ai_timeout",
                "Provider AI không phản hồi sau "
                f"{self._settings.ai_timeout_seconds}s. Thử lại hoặc tăng "
                "POD_AI_TIMEOUT_SECONDS.",
                504,
            ) from exc
        except httpx.RequestError as exc:
            raise AppError(
                "ai_provider_error",
                "Không kết nối được provider AI. Kiểm tra mạng rồi thử lại.",
                502,
            ) from exc

    def _raise_provider_error(self, provider: str, response: httpx.Response) -> None:
        """Map a non-200 provider response onto the stable error envelope."""
        status = response.status_code
        code: str | None = None
        message = ""
        try:
            body = response.json()
        except ValueError:
            body = None
        if isinstance(body, dict):
            err = body.get("error")
            if isinstance(err, dict):
                code = err.get("code") or err.get("status")
                message = str(err.get("message") or "")
            elif isinstance(err, str):
                message = err
        code = str(code) if code is not None else None

        # NOTE: never include the API key here — detail only carries the
        # provider's own status/code plus a truncated message.
        haystack = f"{code or ''} {message}".lower()
        if status in (401, 403):
            raise AppError(
                "ai_auth_failed",
                f"API key bị từ chối bởi provider {provider} (HTTP {status}). "
                "Hãy kiểm tra lại key.",
                401,
                detail={"provider": provider, "provider_status": status},
            )
        if status in (402, 429):
            raise AppError(
                "ai_quota_exceeded",
                f"Tài khoản provider {provider} hết hạn mức hoặc vượt giới hạn "
                f"gọi API (HTTP {status}).",
                429,
                detail={"provider": provider, "provider_status": status, "provider_code": code},
            )
        if any(marker in haystack for marker in _SAFETY_MARKERS):
            raise AppError(
                "ai_safety_blocked",
                "Provider từ chối xử lý ảnh/prompt do chính sách nội dung.",
                422,
                detail={
                    "provider": provider,
                    "provider_code": code,
                    "provider_message": _snippet(message),
                },
            )
        if status == 404:
            raise AppError(
                "ai_provider_error",
                "Provider trả về HTTP 404 — model không tồn tại hoặc sai tên. "
                "Hãy kiểm tra lại tên model.",
                502,
                detail={
                    "provider": provider,
                    "provider_status": status,
                    "provider_code": code,
                    "provider_message": _snippet(message),
                },
            )
        logger.warning(
            "Provider %s returned HTTP %d | code=%s | message=%s",
            provider,
            status,
            code,
            _snippet(message),
        )
        raise AppError(
            "ai_provider_error",
            f"Provider {provider} trả lỗi HTTP {status}.",
            502,
            detail={
                "provider": provider,
                "provider_status": status,
                "provider_code": code,
                "provider_message": _snippet(message),
            },
        )

    # ------------------------------------------------------------------
    # Decode + export
    # ------------------------------------------------------------------
    def _decode_and_save(
        self,
        encoded: str,
        destination: Path,
        provider: str,
        model: str,
        generation_ms: int,
    ) -> AIFlatResult:
        raw = self._decode_base64_image(encoded, provider)
        del encoded

        try:
            with Image.open(io.BytesIO(raw)) as probe:
                probe.verify()
                width, height = probe.size
                fmt = (probe.format or "PNG").upper()
            image = Image.open(io.BytesIO(raw))
            image.load()
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            raise AppError(
                "ai_invalid_response",
                "Provider trả về dữ liệu không phải ảnh hợp lệ.",
                502,
            ) from exc
        del raw

        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            image.save(destination, format="PNG")
        except OSError as exc:
            raise AppError(
                "output_write_failed",
                "Không ghi được ảnh phẳng do AI tạo ra.",
                500,
            ) from exc
        finally:
            image.close()

        output_size = destination.stat().st_size
        logger.info(
            "AI flat extraction | provider=%s | model=%s | size=%dx%d (%s) | "
            "%d ms | %d bytes",
            provider,
            model,
            width,
            height,
            fmt,
            generation_ms,
            output_size,
        )
        return AIFlatResult(
            output_path=destination,
            provider=provider,
            model=model,
            generation_ms=generation_ms,
            image_width=width,
            image_height=height,
            image_format="PNG",
            output_size_bytes=output_size,
        )

    @staticmethod
    def _decode_base64_image(encoded: str, provider: str) -> bytes:
        try:
            return base64.b64decode(encoded)
        except (binascii.Error, ValueError, TypeError) as exc:
            raise AppError(
                "ai_invalid_response",
                f"Provider {provider} trả về dữ liệu ảnh base64 không giải mã được.",
                502,
            ) from exc
