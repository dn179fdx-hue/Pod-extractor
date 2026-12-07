"""POD Extractor AI — application entrypoint (Phases 1-2, Mode A post-processing, Mode B AI extraction)."""
from __future__ import annotations

import logging
import os
import re
import time
import uuid
from contextlib import nullcontext
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.core.config import Settings, get_settings
from backend.core.errors import (
    AppError,
    app_error_handler,
    http_error_handler,
    validation_error_handler,
)
from backend.core.logging_config import configure_logging
from backend.core.schemas import HealthResponse, ModesResponse
from backend.services.ai_flat_extractor import AIFlatExtractor, AIFlatResult
from backend.services.local_remover import LocalRemovalEngine, RemovalResult
from backend.services.post_processor import (
    EROSION_MAX_PX,
    PRESET_CUSTOM,
    PRESET_ORIGINAL,
    SIZE_PRESETS,
    PostProcessor,
    PostProcessOptions,
)
from backend.services.registry import MODES

logger = logging.getLogger("pod_extractor")

ALLOWED_CONTENT_TYPES = {
    "image/png",
    "image/jpeg",
    "image/webp",
    "image/bmp",
}
CHUNK_SIZE = 1024 * 1024
JOB_ID_RE = re.compile(r"^[0-9a-f]{32}$")
POST_PRESETS = (PRESET_ORIGINAL, *SIZE_PRESETS, PRESET_CUSTOM)


def _resolve_post_source_path(raw: str, settings: Settings) -> Path:
    """Resolve a client-supplied source path and confine it to storage/output.

    Accepts absolute paths (e.g. the ``output_path`` returned by
    ``/api/extract/local``) or paths relative to ``storage/output``.
    Anything resolving outside the output directory is rejected so the
    endpoint can never read arbitrary files from disk.
    """
    root = settings.output_dir.resolve()
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = root / candidate
    try:
        resolved = candidate.resolve()
    except OSError as exc:
        raise AppError(
            "invalid_source", "Đường dẫn ảnh nguồn không hợp lệ.", 400
        ) from exc
    root_str = os.path.normcase(str(root))
    resolved_str = os.path.normcase(str(resolved))
    if resolved_str != root_str and not resolved_str.startswith(root_str + os.sep):
        raise AppError(
            "source_not_allowed",
            "Đường dẫn ảnh nguồn phải nằm trong storage/output.",
            400,
            detail={"output_dir": str(root)},
        )
    return resolved


def _check_storage(settings: Settings) -> dict[str, bool]:
    return {
        "temp_dir": settings.temp_dir.is_dir(),
        "output_dir": settings.output_dir.is_dir(),
        "model_cache_dir": settings.model_cache_dir.is_dir(),
        "log_dir": settings.log_dir.is_dir(),
    }


async def _stream_upload(
    file: UploadFile,
    settings: Settings,
    target: Path | None = None,
) -> int:
    """Validate type/extension/size and optionally persist while streaming."""
    filename = file.filename or ""
    suffix = Path(filename).suffix.lower()

    if not filename:
        raise AppError("missing_filename", "Thiếu tên file tải lên.", 400)
    if suffix not in settings.allowed_extensions:
        raise AppError(
            "unsupported_extension",
            f"Định dạng '{suffix or 'không rõ'}' không được hỗ trợ.",
            415,
            detail={"allowed": list(settings.allowed_extensions)},
        )
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise AppError(
            "unsupported_content_type",
            f"Content-Type '{file.content_type}' không hợp lệ.",
            415,
        )

    total = 0
    try:
        with open(target, "wb") if target else nullcontext() as handle:
            while chunk := await file.read(CHUNK_SIZE):
                total += len(chunk)
                if total > settings.max_upload_bytes:
                    raise AppError(
                        "file_too_large",
                        f"File vượt quá giới hạn {settings.max_upload_mb} MB.",
                        413,
                    )
                if handle is not None:
                    handle.write(chunk)
        if total == 0:
            raise AppError("empty_file", "File tải lên rỗng.", 400)
    except Exception:
        if target is not None:
            target.unlink(missing_ok=True)
        raise
    finally:
        await file.seek(0)
    return total


async def _validate_upload(file: UploadFile, settings: Settings) -> int:
    return await _stream_upload(file, settings)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    settings.ensure_directories()
    configure_logging(settings)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        logger.info(
            "Starting %s v%s (phase %s) | temp=%s | output=%s | models=%s | logs=%s",
            settings.app_name,
            settings.app_version,
            settings.phase,
            settings.temp_dir,
            settings.output_dir,
            settings.model_cache_dir,
            settings.log_dir,
        )
        yield
        logger.info("Shutting down %s", settings.app_name)

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Hybrid background-removal / pattern-extraction service with print-ready post-processing.",
        lifespan=lifespan,
    )

    app.state.settings = settings
    app.state.local_engine = LocalRemovalEngine(settings)
    app.state.post_processor = PostProcessor(settings)
    app.state.ai_extractor = AIFlatExtractor(settings)
    app.add_exception_handler(AppError, app_error_handler)
    app.add_exception_handler(RequestValidationError, validation_error_handler)
    app.add_exception_handler(StarletteHTTPException, http_error_handler)

    @app.get("/api/health", response_model=HealthResponse, tags=["system"])
    async def health() -> HealthResponse:
        storage = _check_storage(settings)
        ok = all(storage.values())
        return HealthResponse(
            status="ok" if ok else "degraded",
            app=settings.app_name,
            version=settings.app_version,
            phase=settings.phase,
            mode="hybrid",
            timestamp=datetime.now(timezone.utc),
            storage=storage,
        )

    @app.get("/api/modes", response_model=ModesResponse, tags=["extraction"])
    async def list_modes() -> ModesResponse:
        return ModesResponse(modes=[m.public() for m in MODES.values()])

    @app.post("/api/extract", tags=["extraction"])
    async def extract(
        request: Request,
        file: UploadFile = File(..., description="Ảnh áo thun cần xử lý"),
        mode: str = Form(..., description="background | pattern"),
    ):
        if mode not in MODES:
            raise AppError(
                "invalid_mode",
                f"Chế độ '{mode}' không tồn tại.",
                422,
                detail={"allowed": list(MODES)},
            )

        size = await _validate_upload(file, settings)
        logger.info(
            "extract request accepted | mode=%s | file=%s | bytes=%d | client=%s",
            mode,
            file.filename,
            size,
            request.client.host if request.client else "unknown",
        )

        raise AppError(
            "phase_not_implemented",
            "Endpoint cũ chỉ kiểm tra dữ liệu; dùng /api/extract/local để tách nền.",
            501,
            detail={"mode": mode, "phase": settings.phase},
        )

    @app.get("/api/models/local", tags=["extraction"])
    async def list_local_models(request: Request):
        engine: LocalRemovalEngine = request.app.state.local_engine
        return {
            "default": settings.default_local_model,
            "models": engine.describe_models(),
            "runtime": engine.provider_info(),
            "sessions_loaded": engine.session_count(),
        }

    @app.post("/api/extract/local", tags=["extraction"])
    async def extract_local(
        request: Request,
        file: UploadFile = File(..., description="Ảnh cần tách nền"),
        model: str = Form(settings.default_local_model),
    ):
        engine: LocalRemovalEngine = request.app.state.local_engine
        engine.validate_model(model)

        job_id = uuid.uuid4().hex
        temp_path = settings.temp_dir / f"{job_id}{Path(file.filename or '').suffix.lower()}"
        output_path = settings.output_dir / f"{job_id}.png"

        try:
            size = await _stream_upload(file, settings, target=temp_path)
            logger.info(
                "local extract | job=%s | model=%s | file=%s | bytes=%d | client=%s",
                job_id,
                model,
                file.filename,
                size,
                request.client.host if request.client else "unknown",
            )

            def _run() -> dict:
                result = engine.remove(temp_path, output_path, model)
                info = result.to_dict()
                info["job_id"] = job_id
                info["input_size_bytes"] = size
                info["output_size_bytes"] = output_path.stat().st_size
                return info

            try:
                info = await run_in_threadpool(_run)
            except Exception:
                output_path.unlink(missing_ok=True)
                raise
            info["download_url"] = f"/api/extract/local/{job_id}/result"
            return info
        finally:
            temp_path.unlink(missing_ok=True)

    @app.get("/api/extract/local/{job_id}/result", tags=["extraction"])
    async def extract_local_result(job_id: str):
        if not JOB_ID_RE.fullmatch(job_id):
            raise AppError("invalid_job_id", "job_id không hợp lệ.", 400)
        output_path = settings.output_dir / f"{job_id}.png"
        if not output_path.is_file():
            raise AppError("result_not_found", "Không tìm thấy kết quả cho job này.", 404)
        return FileResponse(
            output_path,
            media_type="image/png",
            filename=f"pod-{job_id[:8]}.png",
        )

    # ------------------------------------------------------------------
    # Mode A post-processing (print-ready export)
    # ------------------------------------------------------------------
    @app.post("/api/process/post", tags=["post-processing"])
    async def process_post(
        request: Request,
        file: UploadFile | None = File(None, description="PNG RGBA sau khi tách nền."),
        job_id: str | None = Form(None, description="job_id của kết quả /api/extract/local."),
        path: str | None = Form(None, description="Đường dẫn PNG kết quả trong storage/output."),
        auto_crop: bool = Form(True, description="Cắt viền trong suốt thừa."),
        crop_padding: int = Form(24, ge=0, description="Đệm px quanh nội dung khi auto-crop."),
        defringe: bool = Form(True, description="Khử viền trắng/đen ở mép bán trong suốt."),
        erosion_px: int = Form(
            0, ge=0, le=EROSION_MAX_PX, description="Xói nhẹ alpha 0-5 px (0 = tắt)."
        ),
        edge_refine: bool = Form(True, description="Làm mượt cạnh alpha, giữ nét mảnh."),
        preset: str = Form(
            PRESET_ORIGINAL,
            description="original | 3600x4800 | 4500x5400 | custom",
        ),
        width: int | None = Form(None, ge=1, description="Bề rộng canvas khi preset=custom."),
        height: int | None = Form(None, ge=1, description="Bề cao canvas khi preset=custom."),
        canvas_padding: int = Form(0, ge=0, description="Đệm px giữa nội dung và mép canvas."),
    ):
        sources = [
            name
            for name, given in (
                ("file", file is not None),
                ("job_id", bool(job_id)),
                ("path", bool(path)),
            )
            if given
        ]
        if not sources:
            raise AppError(
                "missing_source",
                "Cần đúng một nguồn ảnh: file (upload), job_id hoặc path.",
                422,
                detail={"allowed": ["file", "job_id", "path"]},
            )
        if len(sources) > 1:
            raise AppError(
                "multiple_sources",
                f"Chỉ được dùng một nguồn ảnh (nhận được: {', '.join(sources)}).",
                422,
                detail={"received": sources},
            )

        preset_normalized = preset.strip().lower()
        if preset_normalized not in POST_PRESETS:
            raise AppError(
                "invalid_postprocess_options",
                f"Preset kích thước '{preset}' không tồn tại.",
                422,
                detail={"allowed": list(POST_PRESETS)},
            )
        if preset_normalized == PRESET_CUSTOM and (not width or not height):
            raise AppError(
                "invalid_postprocess_options",
                "Preset 'custom' cần width và height nguyên dương.",
                422,
                detail={"width": width, "height": height},
            )
        if preset_normalized != PRESET_CUSTOM and (width is not None or height is not None):
            raise AppError(
                "invalid_postprocess_options",
                "width/height chỉ dùng khi preset='custom'.",
                422,
                detail={"preset": preset_normalized},
            )

        processor: PostProcessor = request.app.state.post_processor
        options = PostProcessOptions(
            auto_crop=auto_crop,
            padding=crop_padding,
            defringe=defringe,
            erosion_px=erosion_px,
            edge_refine=edge_refine,
            size_preset=preset_normalized,
            width=width,
            height=height,
            canvas_padding=canvas_padding,
        )

        post_job_id = uuid.uuid4().hex
        destination = settings.output_dir / f"{post_job_id}.png"
        temp_path: Path | None = None
        client_host = request.client.host if request.client else "unknown"
        try:
            if file is not None:
                filename = file.filename or ""
                if (
                    Path(filename).suffix.lower() != ".png"
                    or (file.content_type or "") != "image/png"
                ):
                    raise AppError(
                        "unsupported_extension",
                        "Post-processing chỉ nhận PNG đã tách nền (kênh alpha).",
                        415,
                        detail={"expected": ".png với Content-Type image/png"},
                    )
                temp_path = settings.temp_dir / f"{post_job_id}.png"
                size = await _stream_upload(file, settings, target=temp_path)
                source: Path = temp_path
                source_kind = "upload"
                logger.info(
                    "post-process request | job=%s | source=upload | file=%s | "
                    "bytes=%d | client=%s",
                    post_job_id,
                    filename,
                    size,
                    client_host,
                )
            elif job_id:
                if not JOB_ID_RE.fullmatch(job_id):
                    raise AppError("invalid_job_id", "job_id không hợp lệ.", 400)
                source = settings.output_dir / f"{job_id}.png"
                if not source.is_file():
                    raise AppError(
                        "result_not_found",
                        "Không tìm thấy kết quả tách nền cho job này.",
                        404,
                    )
                source_kind = "job_id"
                logger.info(
                    "post-process request | job=%s | source=job_id %s | client=%s",
                    post_job_id,
                    job_id,
                    client_host,
                )
            else:
                source = _resolve_post_source_path(path, settings)  # type: ignore[arg-type]
                if source.suffix.lower() != ".png":
                    raise AppError(
                        "unsupported_extension",
                        "Ảnh nguồn post-process phải là file .png.",
                        415,
                    )
                if not source.is_file():
                    raise AppError(
                        "result_not_found", "Không tìm thấy file ảnh nguồn.", 404
                    )
                source_kind = "path"
                logger.info(
                    "post-process request | job=%s | source=path %s | client=%s",
                    post_job_id,
                    source.name,
                    client_host,
                )

            def _run() -> dict:
                result = processor.process(source, destination, options)
                info = result.to_dict()
                info["job_id"] = post_job_id
                info["source"] = source_kind
                return info

            try:
                info = await run_in_threadpool(_run)
            except Exception:
                destination.unlink(missing_ok=True)
                raise
            info["download_url"] = f"/api/process/post/{post_job_id}/result"
            return info
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

    @app.get("/api/process/post/{job_id}/result", tags=["post-processing"])
    async def process_post_result(job_id: str):
        if not JOB_ID_RE.fullmatch(job_id):
            raise AppError("invalid_job_id", "job_id không hợp lệ.", 400)
        output_path = settings.output_dir / f"{job_id}.png"
        if not output_path.is_file():
            raise AppError(
                "result_not_found", "Không tìm thấy kết quả post-process cho job này.", 404
            )
        return FileResponse(
            output_path,
            media_type="image/png",
            filename=f"pod-post-{job_id[:8]}.png",
        )

    # ------------------------------------------------------------------
    # Mode B — AI flat design extraction (Phase 4)
    # ------------------------------------------------------------------
    @app.post("/api/extract/mode-b", tags=["extraction"])
    async def extract_mode_b(
        request: Request,
        file: UploadFile = File(..., description="Ảnh mockup áo cần trích xuất họa tiết"),
        provider: str = Form(settings.ai_default_provider, description="openai | gemini"),
        api_key: str = Form("", description="API key của provider — chỉ dùng cho request này, không lưu."),
        model: str | None = Form(None, description="Model AI tùy chọn (bỏ trống dùng mặc định của provider)."),
        prompt_hint: str = Form("", description="Gợi ý thêm cho AI (tùy chọn)."),
        local_model: str = Form(settings.default_local_model, description="Model tách nền local chạy sau khi AI dựng phẳng."),
    ):
        extractor: AIFlatExtractor = request.app.state.ai_extractor
        engine: LocalRemovalEngine = request.app.state.local_engine
        engine.validate_model(local_model)
        extractor.validate_provider(provider)
        model_name = extractor.resolve_model(provider, model)

        job_id = uuid.uuid4().hex
        flat_job_id = uuid.uuid4().hex
        temp_path = settings.temp_dir / f"{job_id}{Path(file.filename or '').suffix.lower()}"
        flat_temp_path = settings.temp_dir / f"{flat_job_id}.png"
        cutout_path = settings.output_dir / f"{job_id}.png"
        flat_output_path = settings.output_dir / f"{flat_job_id}.png"

        try:
            size = await _stream_upload(file, settings, target=temp_path)
            if temp_path.suffix == ".bmp":
                raise AppError(
                    "unsupported_extension",
                    "Mode B nhận PNG, JPG hoặc WebP — provider AI không nhận BMP.",
                    415,
                    detail={"allowed": [".png", ".jpg", ".jpeg", ".webp"]},
                )
            logger.info(
                "mode-b request | job=%s | provider=%s | model=%s | local=%s | "
                "file=%s | bytes=%d | client=%s",
                job_id,
                provider,
                model_name,
                local_model,
                file.filename,
                size,
                request.client.host if request.client else "unknown",
            )

            def _run() -> tuple[AIFlatResult, RemovalResult]:
                flat = extractor.extract_flat(
                    temp_path,
                    flat_temp_path,
                    provider=provider,
                    api_key=api_key,
                    model=model_name,
                    prompt_hint=prompt_hint,
                )
                try:
                    removal = engine.remove(flat_temp_path, cutout_path, local_model)
                except Exception:
                    cutout_path.unlink(missing_ok=True)
                    raise
                try:
                    flat_temp_path.replace(flat_output_path)
                except OSError as exc:
                    cutout_path.unlink(missing_ok=True)
                    raise AppError(
                        "output_write_failed",
                        "Không lưu được ảnh phẳng trung gian vào storage/output.",
                        500,
                    ) from exc
                return flat, removal

            started = time.perf_counter()
            try:
                flat, removal = await run_in_threadpool(_run)
            except Exception:
                # flat_output_path only exists once every step has succeeded.
                flat_output_path.unlink(missing_ok=True)
                raise
            info = removal.to_dict()
            info.update(
                {
                    "mode": "mode_b",
                    "job_id": job_id,
                    "flat_job_id": flat_job_id,
                    "download_url": f"/api/extract/local/{job_id}/result",
                    "flat_download_url": f"/api/extract/local/{flat_job_id}/result",
                    "provider": provider,
                    "ai_model": flat.model,
                    "ai_generation_ms": flat.generation_ms,
                    "flat_width": flat.image_width,
                    "flat_height": flat.image_height,
                    "flat_size_bytes": flat_output_path.stat().st_size,
                    "input_size_bytes": size,
                    "total_time_ms": int((time.perf_counter() - started) * 1000),
                }
            )
            return info
        finally:
            temp_path.unlink(missing_ok=True)
            flat_temp_path.unlink(missing_ok=True)

    if settings.frontend_dir.is_dir():
        assets = settings.frontend_dir / "assets"
        if assets.is_dir():
            app.mount("/assets", StaticFiles(directory=assets), name="assets")

        @app.get("/", include_in_schema=False)
        async def index() -> FileResponse:
            if not settings.index_file.is_file():
                raise AppError("frontend_missing", "Không tìm thấy frontend/index.html.", 500)
            return FileResponse(settings.index_file)

        @app.get("/favicon.ico", include_in_schema=False)
        async def favicon() -> FileResponse:
            icon = settings.frontend_dir / "favicon.ico"
            if not icon.is_file():
                raise AppError("not_found", "favicon.ico không tồn tại.", 404)
            return FileResponse(icon)

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    _settings = get_settings()
    uvicorn.run(
        "backend.main:app",
        host=_settings.host,
        port=_settings.port,
        reload=_settings.reload,
    )
